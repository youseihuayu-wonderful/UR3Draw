"""Main-thread MuJoCo execution of camera-fed grayscale and color pencil planners."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import queue
import sys
import threading
from typing import Iterator

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from camera_targets import CameraDrawing, load_drawing
from camera_feedback_runtime import CameraFeedbackSource
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.pencil.pencil_tip import TipState
from ur3_draw.runtime.camera_renderer import CameraView, SCENE_GEOM_MARGIN
from ur3_draw.runtime.drawing_env import WRIST_CAMERA
from ur3_draw.runtime.drawing_rig import BRUSH, PENCIL, Workcell
from ur3_draw.runtime.pencil_setup import PencilSetup
from ur3_draw.sketch_planning.glide_target_builder import GlideTargetBuilder
from ur3_draw.sketch_planning.loop_planner import LoopPlanner
from ur3_draw.sketch_planning.sketch_episode import SketchBox
from ur3_draw.sketch_planning.sketch_target_builder import SketchPlan
from ur3_draw.sketch_planning.tone_goal import ToneGoal

_PLANNER_TIMEOUT_S = 30.0


class _Cancelled(BaseException):
    """Internal cooperative cancellation, never a planner or source failure."""


@dataclass
class _Request:
    kind: str
    value: object = None
    ready: threading.Event = field(default_factory=threading.Event)
    result: object = None

    def reply(self, result: object = None) -> None:
        self.result = result
        self.ready.set()


class _PlanningBridge:
    """Only immutable tool states and message passing; no live rig references."""

    def __init__(self, held: TipState, tray: tuple[TipState | None, ...]) -> None:
        self.requests: queue.Queue[_Request] = queue.Queue()
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._pending: _Request | None = None
        self._held, self._tray = held, tray

    def request(self, kind: str, value: object = None) -> object:
        request = _Request(kind, value)
        with self._lock:
            if self.cancelled.is_set():
                raise _Cancelled()
            self._pending = request
            self.requests.put(request)
        request.ready.wait()
        with self._lock:
            self._pending = None
            if self.cancelled.is_set():
                raise _Cancelled()
        return request.result

    def cancel(self) -> None:
        with self._lock:
            self.cancelled.set()
            if self._pending is not None:
                self._pending.ready.set()

    def reset(self) -> None:
        self.request("reset")

    def add(self, plan: SketchPlan) -> None:
        self.request("add", plan)

    def drawn(self, box: SketchBox, shape: tuple[int, int]) -> np.ndarray:
        return self.request("drawn", (box, shape))

    def set_color(self, rgb) -> None:
        self.request("color", tuple(float(channel) for channel in rgb))

    def held(self) -> TipState:
        return self._held

    def tray(self) -> tuple[TipState | None, ...]:
        return self._tray


class _LiveGoal(ToneGoal):
    def __init__(self, settings, bridge: _PlanningBridge) -> None:
        super().__init__(settings)
        self._bridge = bridge

    def goal(self, target, px_per_m: float, top: float) -> np.ndarray:
        value = super().goal(target, px_per_m, top)
        value.setflags(write=False)
        self._bridge.request("goal", value)
        return value


def _plan(bridge: _PlanningBridge, settings, pencil: PencilConfig,
          cell: Workcell, target, placement: GlyphPlacement, rgb: np.ndarray | None = None) -> None:
    # A call-only trace supplies cancellation points inside original planning code,
    # including before it reaches its first DrawingSource handshake. It never
    # interrupts bridge locks, NumPy internals, or any main-thread physics code.
    def cancel_at_call(frame, event, arg):
        if (event == "call" and bridge.cancelled.is_set()
                and frame.f_globals.get("__name__", "").startswith(
                    ("ur3_draw.", "sketch_targets.", "color_planner"))):
            raise _Cancelled()
        return None

    sys.settrace(cancel_at_call)
    try:
        if rgb is None:
            planner = LoopPlanner(settings, pencil, cell, bridge)
            planner.tone_goal = _LiveGoal(settings.goal, bridge)
            planner.plan(target, placement)
        else:
            from color_planner import ColorPlanner
            ColorPlanner(settings, pencil, cell, bridge).plan(rgb, placement)
        if not bridge.cancelled.is_set():
            bridge.requests.put(_Request("complete"))
    except _Cancelled:
        pass
    except Exception as error:
        if not bridge.cancelled.is_set():
            bridge.requests.put(_Request("error", error))
    finally:
        sys.settrace(None)


class _DisplayRenderer:
    """Separate display contexts: a free overview and the native wrist camera."""

    def __init__(self, source: CameraFeedbackSource) -> None:
        self.model = source.rig.scene.arm_scene.model
        # Only free cameras use this global FOV. Named cam_high keeps its own
        # unchanged pose and calibrated model.cam_fovy throughout the episode.
        self.model.vis.global_.fovy = 55.0
        self.views: dict[str, CameraView] = {}
        cell = source.cell
        target = (np.asarray(cell.layout.left.pos) + np.asarray(cell.layout.right.pos)) / 2.0
        target += np.array([0.3, 0.0, 0.23])
        position = np.asarray(cell.layout.cam_high.lens) + np.array([0.0, 0.0, 0.55])
        backward = position - target
        distance = float(np.linalg.norm(backward))
        try:
            for name, height, width in (("overview", 360, 640), ("wrist", 240, 320)):
                camera = mujoco.MjvCamera()
                if name == "overview":
                    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
                    camera.lookat[:] = target
                    camera.distance = distance
                    camera.azimuth = math.degrees(math.atan2(backward[1], backward[0]))
                    camera.elevation = -math.degrees(math.asin(backward[2] / distance))
                else:
                    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    camera.fixedcamid = self.model.camera(WRIST_CAMERA).id
                scene = mujoco.MjvScene(self.model, maxgeom=self.model.ngeom + SCENE_GEOM_MARGIN)
                gl = mujoco.GLContext(width, height)
                context = None
                try:
                    gl.make_current()
                    context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
                    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, context)
                    context.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
                    self.views[name] = CameraView(gl, context, scene, mujoco.MjvOption(), camera,
                                                  mujoco.MjrRect(0, 0, width, height), height, width)
                except Exception:
                    if context is not None:
                        context.free()
                    gl.free()
                    raise
        except Exception:
            self.close()
            raise

    def render(self, data, texture_id: int, upload: bool) -> dict[str, np.ndarray]:
        images = {}
        for name, view in self.views.items():
            view.gl.make_current()
            if upload:
                mujoco.mjr_uploadTexture(self.model, view.context, texture_id)
            mujoco.mjv_updateScene(self.model, data, view.option, None, view.camera,
                                   mujoco.mjtCatBit.mjCAT_ALL.value, view.scene)
            image = np.empty((view.height, view.width, 3), dtype=np.uint8)
            mujoco.mjr_render(view.rect, view.scene, view.context)
            mujoco.mjr_readPixels(image, None, view.rect, view.context)
            image[:] = image[::-1]
            images[name] = image
        return images

    def close(self) -> None:
        for view in self.views.values():
            view.gl.make_current()
            view.context.free()
            view.gl.free()
        self.views.clear()


class UR3CameraSimulation:
    """An online episode: one generator event per tick, no recorded playback.

    All public methods run on the creating main thread. The sole worker performs
    only planning computations and waits for the main-thread source.
    """

    def __init__(self, root: Path, drawing: CameraDrawing | None = None) -> None:
        self._thread = threading.current_thread()
        if self._thread is not threading.main_thread():
            raise RuntimeError("UR3CameraSimulation must be created on the main thread for OpenGL")
        self._closed = False
        self._source: CameraFeedbackSource | None = None
        self._display: _DisplayRenderer | None = None
        self._worker: threading.Thread | None = None
        self._bridge: _PlanningBridge | None = None
        self._events: Iterator[str] | None = None
        self._prepared: Iterator[str] | None = None
        self._request: _Request | None = None
        root = Path(root).resolve()
        brush = BrushConfig.load(root / BRUSH)
        self._nominal = PencilConfig.load(root / PENCIL)
        self._drawing = drawing if drawing is not None else load_drawing("geometry")
        if self._drawing.tip_radius_m is not None:
            self._nominal = replace(self._nominal, tip_radius=self._drawing.tip_radius_m)
        physical = replace(self._nominal,
                           wear_coefficient=self._nominal.wear_coefficient * self._drawing.deposition_gain)
        self._planning_cell = Workcell(root, brush, self._nominal, PencilSetup.plain())
        self._physical_cell = Workcell(root, brush, physical, PencilSetup.plain())
        self._settings, self._target = self._drawing.settings, self._drawing.target
        centre = np.asarray(self._planning_cell.canvas.canvas_map.ur3_centre_xy, dtype=float)
        extent = self._drawing.size_m * np.asarray(self._target.shape, dtype=float) / max(self._target.shape)
        self._extent_mm = tuple(float(value * 1000.0) for value in extent)
        self._placement = GlyphPlacement(top_left_xy=centre - extent / 2.0, size=self._drawing.size_m)
        self._box = SketchBox(self._planning_cell, self._nominal, self._placement, self._target.shape)
        self._builder = GlideTargetBuilder(self._planning_cell.canvas, self._nominal,
                                           self._settings.motion, self._settings.contour_force,
                                           self._settings.glide)
        try:
            self._reset()
        except Exception as error:
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(f"Camera runtime cleanup also failed: {cleanup_error}")
            raise

    def _check_thread(self) -> None:
        if threading.current_thread() is not self._thread:
            raise RuntimeError("UR3CameraSimulation may only be used on its creating main thread")

    def _check_open(self) -> None:
        self._check_thread()
        if self._closed:
            raise RuntimeError("UR3CameraSimulation is closed")

    def _cancel_worker(self) -> None:
        if self._bridge is not None:
            self._bridge.cancel()
        if self._worker is not None:
            self._worker.join(_PLANNER_TIMEOUT_S)
            if self._worker.is_alive():
                raise TimeoutError("The camera planning worker did not stop after cancellation")
        self._worker = None
        self._bridge = None
        self._request = None
        if self._events is not None:
            self._events.close()
            self._events = None
        if self._prepared is not None:
            self._prepared.close()
            self._prepared = None

    def _release_source(self) -> None:
        try:
            if self._display is not None:
                self._display.close()
        finally:
            self._display = None
            if self._source is not None:
                try:
                    self._source.close()
                finally:
                    self._source = None

    def _reset(self) -> None:
        self._cancel_worker()
        self._release_source()
        self._status, self._phase, self._error = "ready", "ready", None
        self._step = self._strokes_started = self._batch = 0
        self._stroke_index = -1
        self._last_read: int | None = None
        self._planned_from: int | None = None
        self._goal: np.ndarray | None = None
        self._ink_panel: np.ndarray | None = None
        self._frames: dict[str, np.ndarray] | None = None
        self._camera_error: float | None = None
        self._tip_error = self._max_tip_error = 0.0
        self._ik_nonconverged = self._contact_steps = 0
        self._target_force = self._measured_force = self._force_offset = 0.0
        self._texture_dirty = True
        source_type = CameraFeedbackSource
        if self._drawing.rgb is not None:
            from color_feedback_runtime import ColorFeedbackSource
            source_type = ColorFeedbackSource
        self._source = source_type(self._planning_cell, self._physical_cell, self._builder,
                                   self._box, self._target.shape, None)
        self._prepared = self._source.reset_steps()
        if next(self._prepared) != "initialise":
            raise RuntimeError("The camera source did not prepare its zero-step survey pose")
        self._display = _DisplayRenderer(self._source)
        self._joint_addresses = self._source.rig.scene.arm_scene.right.qpos_adr

    def _start_worker(self) -> None:
        self._bridge = _PlanningBridge(self._source.held(), tuple(self._source.tray()))
        self._worker = threading.Thread(target=_plan, name="UR3CameraPlanner",
                                        args=(self._bridge, self._settings, self._nominal,
                                              self._planning_cell, self._target, self._placement,
                                              self._drawing.rgb))
        self._worker.start()
        self._status, self._phase = "running", "planning"

    def _fail(self, error: Exception) -> None:
        self._status, self._phase = "error", "error"
        self._error = f"{type(error).__name__}: {error}"
        self._ink_panel = None
        try:
            self._cancel_worker()
        except Exception as cancellation_error:
            error.add_note(f"Planner cancellation also failed: {cancellation_error}")
            self._error += f"; cancellation: {cancellation_error}"

    def command(self, action: str) -> None:
        self._check_open()
        if action not in ("start", "pause", "resume", "reset"):
            raise ValueError(f"Unknown UR3 camera action: {action!r}")
        try:
            if action == "reset":
                self._reset()
            elif action == "start":
                if self._status != "ready":
                    self._reset()
                self._start_worker()
            elif action == "pause" and self._status == "running":
                self._status = "paused"
            elif action == "resume" and self._status == "paused":
                self._status = "running"
        except Exception as error:
            self._fail(error)
            raise

    def _update_diagnostics(self) -> None:
        # Consume each executed trace row exactly once, including initial settling.
        trace = self._source.trace
        while self._step < len(trace):
            row = trace[self._step]
            self._step += 1
            self._stroke_index = int(row["stroke_index"])
            self._strokes_started = max(self._strokes_started, self._stroke_index + 1)
            self._target_force = float(row["target_force_N"])
            self._measured_force = float(row["measured_force_N"])
            self._force_offset = float(row["offset_mm"])
            self._tip_error = 1000.0 * math.sqrt(sum(
                (row[f"actual_{axis}_m"] - row[f"planned_{axis}_m"]) ** 2 for axis in "xyz"))
            if not math.isfinite(self._tip_error):
                raise FloatingPointError("The simulated UR3 tip error is not finite")
            self._max_tip_error = max(self._max_tip_error, self._tip_error)
            self._ik_nonconverged += int(not row["ik_converged"])
            self._contact_steps += int(row["arm_contacts"] > 0)
            self._texture_dirty = True

    def _score_observation(self) -> None:
        reading = self._source.latest_observation
        self._camera_error = (float(np.mean(np.abs(reading - self._goal)))
                              if reading is not None and self._goal is not None else None)
        self._ink_panel = None

    def tick(self, *, wait: bool = False) -> bool:
        """Advance at most one source event; waiting never changes physics pacing."""
        self._check_open()
        if self._status != "running":
            return False
        try:
            if self._events is None:
                try:
                    request = self._bridge.requests.get(timeout=_PLANNER_TIMEOUT_S) if wait else \
                        self._bridge.requests.get_nowait()
                except queue.Empty:
                    if wait:
                        raise TimeoutError("Timed out waiting for the camera planner") from None
                    return False
                if request.kind == "goal":
                    self._goal = request.value
                    self._score_observation()
                    request.reply()
                    return True
                if request.kind == "color":
                    self._source.set_color(request.value)
                    self._texture_dirty = True
                    self._phase = "select_color"
                    request.reply()
                    return True
                if request.kind == "drawn":
                    box, shape = request.value
                    reading = self._source.drawn(box, shape)
                    self._last_read = int(self._source.snapshots[-1]["index"])
                    request.reply(reading)
                    self._phase = "planning"
                    return True
                if request.kind == "complete":
                    self._worker.join(_PLANNER_TIMEOUT_S)
                    if self._worker.is_alive():
                        raise TimeoutError("The completed camera planning worker did not exit")
                    self._status, self._phase = "complete", "complete"
                    return True
                if request.kind == "error":
                    raise request.value
                if request.kind == "reset":
                    if self._prepared is None:
                        raise RuntimeError("The planner requested a second source reset")
                    self._events, self._prepared = self._prepared, None
                elif request.kind == "add":
                    self._batch += 1
                    self._planned_from = self._last_read
                    self._events = self._source.add_steps(request.value)
                else:
                    raise RuntimeError(f"Unknown camera planner request: {request.kind}")
                self._request = request
            try:
                self._phase = next(self._events)
            except StopIteration:
                self._events = None
                self._request.reply()
                self._request = None
                self._phase = "planning"
            self._update_diagnostics()
            if self._phase == "observed":
                self._score_observation()
            return True
        except Exception as error:
            self._fail(error)
            raise

    def state(self) -> dict[str, object]:
        self._check_open()
        source = self._source
        data = source.rig.env.data
        observation = source.snapshots[-1] if source.latest_observation is not None else None
        now = float(data.time)
        return dict(mode="camera", robot="UR3", status=self._status, phase=self._phase,
                    target_id=self._drawing.key, target_title=self._drawing.title,
                    target_description=self._drawing.description, target_shape=self._target.shape,
                    drawing_extent_mm=self._extent_mm,
                    color_mode=self._drawing.rgb is not None,
                    color_rgb=([round(255 * float(c)) for c in source.color_rgb]
                               if self._drawing.rgb is not None else None),
                    color_switches=source.color_switches if self._drawing.rgb is not None else 0,
                    step=self._step, total_steps=self._step if self._status == "complete" else None,
                    simulation_time_s=now, stroke_index=self._stroke_index,
                    strokes_total=self._settings.max_strokes, strokes_started=self._strokes_started,
                    batch=self._batch, observations=len(source.snapshots), feedback_reads=source.feedback_reads,
                    observation_time_s=observation["time_s"] if observation else None,
                    observation_age_s=max(0.0, now - observation["time_s"]) if observation else None,
                    observation_sha256=observation["observation_sha256"] if observation else None,
                    planned_from_observation=self._planned_from,
                    target_force_N=self._target_force, measured_force_N=self._measured_force,
                    force_offset_mm=self._force_offset, tip_error_mm=self._tip_error,
                    max_tip_error_mm=self._max_tip_error, ik_nonconverged=self._ik_nonconverged,
                    contact_steps=self._contact_steps, joints_rad=data.qpos[self._joint_addresses].tolist(),
                    camera_error_mae=self._camera_error if observation else None,
                    engine_version=mujoco.__version__, error=self._error)

    def _observation_panel(self) -> np.ndarray:
        if self._ink_panel is not None:
            return self._ink_panel
        panel = Image.new("RGB", (640, 366), (241, 244, 248))
        draw = ImageDraw.Draw(panel)
        color = self._drawing.rgb is not None
        target = self._drawing.rgb if color else self._target.darkness
        title = "RGB drawing target" if color else (
            "Exact planner ToneGoal" if self._goal is not None else "Input target (goal pending)")
        draw.text((16, 12), title, fill=(25, 35, 50))
        draw.text((336, 12), "Latest camera observation", fill=(25, 35, 50))
        reading = self._source.latest_observation
        height, width = self._target.shape
        scale = 288.0 / max(height, width)
        tile_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        for x, values in ((16, self._goal if self._goal is not None else target), (336, reading)):
            left, top = x + (288 - tile_size[0]) // 2, 40 + (288 - tile_size[1]) // 2
            if values is None:
                draw.rectangle((left, top, left + tile_size[0] - 1, top + tile_size[1] - 1),
                               fill=(225, 230, 237))
                draw.text((left + 12, 172), "Waiting for camera capture", fill=(65, 75, 90))
            else:
                pixels = np.clip(values, 0.0, 1.0) if color else 1.0 - np.clip(values, 0.0, 1.0)
                pixels = np.rint(255.0 * pixels).astype(np.uint8)
                tile = Image.fromarray(pixels).resize(tile_size, Image.Resampling.NEAREST)
                panel.paste(tile, (left, top))
        draw.text((16, 342), "RGB pigment layers / virtual color" if color else "Darkness: white 0, black 1",
                  fill=(65, 75, 90))
        if reading is not None:
            observation = self._source.snapshots[-1]
            label = f"Capture {observation['index']} at {observation['time_s']:.2f}s; age in live status"
        else:
            label = "No validated camera reading available"
        draw.text((336, 342), label, fill=(65, 75, 90))
        self._ink_panel = np.asarray(panel)
        return self._ink_panel

    def render(self) -> dict[str, np.ndarray]:
        self._check_open()
        try:
            # Reuse unchanged physical views. Re-rendering an identical native GL
            # scene can vary by one intensity level and needlessly unfreeze pixels.
            if self._frames is None or self._texture_dirty:
                self._frames = self._display.render(self._source.rig.env.data,
                                                     self._source.rig.scene.paper_texture_id, True)
                for image in self._frames.values():
                    image.setflags(write=False)
                self._texture_dirty = False
            self._frames["ink"] = self._observation_panel()
            return self._frames
        except Exception as error:
            self._fail(error)
            raise

    def close(self) -> None:
        self._check_thread()
        if self._closed:
            return
        # Do not release a source until its planner is stopped. A failed join is
        # reported and remains retryable rather than orphaning a live worker.
        self._cancel_worker()
        try:
            self._release_source()
        finally:
            self._closed = True

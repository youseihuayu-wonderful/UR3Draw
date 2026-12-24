"""Streaming UR3 pencil execution with a calibrated, image-only drawing source.

The force controller uses the nominal paper/tool model and simulated wrist
measurements. The outer planner receives only rectified camera pixels. Executed
ink is exported separately for evaluation, never substituted for an observation.
"""
from __future__ import annotations

import csv
from collections import deque
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
from PIL import Image

from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.pencil.pencil_tip import TipState
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.drawing_env import CAM_HIGH
from ur3_draw.runtime.drawing_rig import FORCE_SEED, DrawingRig, Workcell
from ur3_draw.runtime.force_loop import ForceLoop, ForceLoopSettings
from ur3_draw.runtime.paper_view import PaperView, PhotometricMap
from ur3_draw.runtime.sensor_model import SensorModel, SensorSettings
from ur3_draw.sketch_planning.camera_source import (
    FEEDBACK_SIZE, SETTLE_ROWS, SIGNED, SURVEY_HEIGHT, SURVEY_XY, ArmCameraSource,
)
from ur3_draw.sketch_planning.drawing_source import sample_on_grid
from ur3_draw.sketch_planning.glide_target_builder import GlideTargetBuilder
from ur3_draw.sketch_planning.press_force import press_force
from ur3_draw.sketch_planning.sketch_episode import SketchBox
from ur3_draw.sketch_planning.sketch_target_builder import SketchPlan

SENSOR_SEED = 4
SENSOR_CONFIG = "configs/sensor.json"
PHOTOMETRIC_CONFIG = "configs/paper_view_sensor_flat.json"
FLAT_FIELD = "configs/paper_view_sensor_flat_1920x1080.png"


class CameraFeedbackSource:
    """One recorded episode, using the upstream DrawingSource interface.

    planning_cell holds the controller's known tool model. physical_cell can have
    a different graphite transfer coefficient; its hidden grade must not leak
    through held(). Geometry, motion and force-controller settings are unchanged.
    """

    def __init__(self, planning_cell: Workcell, physical_cell: Workcell,
                 builder: GlideTargetBuilder, box: SketchBox, shape: tuple[int, int],
                 output: Path | None) -> None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("MuJoCo camera contexts must be created on the main thread")
        if planning_cell.pencil is None:
            raise ValueError("The camera experiment needs a nominal pencil configuration")
        self.cell = planning_cell
        self.physical_cell = physical_cell
        self.builder = builder
        self.box = box
        self.shape = tuple(shape)
        self.output = Path(output) if output is not None else None
        if self.output is not None:
            self.output.mkdir(parents=True, exist_ok=False)
        self.settings = ForceLoopSettings()
        self.sensor_settings = SensorSettings.load(planning_cell.root / SENSOR_CONFIG)
        self._known_tip = planning_cell.pencil_setup.held_tip(planning_cell.pencil)
        scene = DrawingRig.tool_scene(physical_cell, capacity=0, tool="pencil")
        model = scene.arm_scene.model
        self.camera_fovy_deg = float(model.cam_fovy[model.camera(CAM_HIGH).id])
        if (self.sensor_settings.size != FEEDBACK_SIZE or
                not np.isclose(self.sensor_settings.fovy_deg, self.camera_fovy_deg, rtol=0, atol=1e-9)):
            raise ValueError("The original camera FOV/size does not match its sensor calibration")
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), FEEDBACK_SIZE[1])
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), FEEDBACK_SIZE[0])
        # Dynamics never render observations or upload textures per control row.
        with ExitStack() as resources:
            self.rig = DrawingRig(physical_cell, scene, CameraRenderer(model, {}),
                                  self._make_ink(physical_cell, scene), command_delay=0)
            resources.callback(self.rig.close)
            self.renderer = CameraRenderer(model, {CAM_HIGH: FEEDBACK_SIZE})
            resources.callback(self.renderer.close)
            with Image.open(planning_cell.root / FLAT_FIELD) as flat_image:
                flat = np.asarray(flat_image.convert("RGB"))
            self.view = PaperView(CAM_HIGH, FEEDBACK_SIZE,
                                  PhotometricMap.load(planning_cell.root / PHOTOMETRIC_CONFIG,
                                                      CAM_HIGH, FEEDBACK_SIZE),
                                  self.rig.ink.raster_shape(), flat)
            self._sensor = SensorModel(self.sensor_settings, SENSOR_SEED)
            resources.pop_all()
        right = scene.arm_scene.right
        self._site = right.pen_tip_site_id
        self._joint_addresses = right.qpos_adr
        self._loop = ForceLoop(self.settings, planning_cell.pencil.holder_stiffness,
                               self.rig.env.force_sensor, self._site, planning_cell.paper_top)
        self.survey = np.array([*SURVEY_XY, planning_cell.canvas.canvas_map.paper_top_z + SURVEY_HEIGHT])
        self.trace: list[dict] = []
        self.snapshots: list[dict] = []
        self.feedback_log: list[dict] = []
        self.feedback_reads = 0
        self._strokes = 0
        self._batches = 0
        self._started = False
        self._reading: np.ndarray | None = None
        self.latest_image: np.ndarray | None = None
        self._warm: np.ndarray | None = None
        self._tip = self.survey.copy()

    def _make_ink(self, cell: Workcell, scene):
        """Build execution ink without changing contact, force or camera mechanics."""
        return DrawingRig.tool_ink(cell, scene, "pencil")

    def metadata(self) -> dict:
        return dict(camera=CAM_HIGH, camera_size=list(FEEDBACK_SIZE), camera_fovy_deg=self.camera_fovy_deg,
                    sensor_seed=SENSOR_SEED, force_noise_seed=FORCE_SEED, reading=SIGNED,
                    force_loop=asdict(self.settings), camera_pose="unchanged upstream",
                    calibration_files={path: hashlib.sha256((self.cell.root / path).read_bytes()).hexdigest()
                                       for path in (SENSOR_CONFIG, PHOTOMETRIC_CONFIG, FLAT_FIELD)})

    def reset(self) -> None:
        deque(self.reset_steps(), maxlen=0)

    def reset_steps(self) -> Iterator[str]:
        """Yield after each control row; observation events never advance physics."""
        if self._started:
            raise RuntimeError("A camera source owns one episode; create a new source for another run")
        yaw = float(self.builder.yaw_of(self.survey[None, :])[0])
        target = self.cell.frame.to_world(self.survey[None, :])[0]
        first = self.rig.ik.solve_from_seeds(target, PenIK.pen_down_quat(self.cell.canvas.pen_yaw + yaw))
        if not first.converged:
            raise RuntimeError("Initial survey-pose IK did not converge")
        self.rig.env.reset(first.q)
        self._loop.reset()
        self._warm = first.q
        self._started = True
        yield "initialise"
        yield from self._air_steps(np.repeat(self.survey[None, :], SETTLE_ROWS, axis=0), "initial_settle")
        yield "observe"
        self._capture()
        yield "observed"

    def add(self, plan: SketchPlan) -> None:
        deque(self.add_steps(plan), maxlen=0)

    def add_steps(self, plan: SketchPlan) -> Iterator[str]:
        if not self._started:
            raise RuntimeError("Reset the camera source before drawing")
        painter = self.cell.canvas.canvas_map.to_ur3(plan.targets_burger)
        self._batches += 1
        yield from self._air_steps(self.builder.transit(self._tip, painter[0]), "transit")
        yield from self._row_steps(painter, plan.yaw, plan.depth, "draw", plan.stroke_index)
        self._strokes += len(plan.strokes.strokes)
        yield from self._air_steps(self.builder.transit(painter[-1], self.survey), "survey")
        yield from self._air_steps(np.repeat(self.survey[None, :], SETTLE_ROWS, axis=0), "settle")
        self._tip = self.survey.copy()
        yield "observe"
        self._capture()
        yield "observed"

    @property
    def latest_observation(self) -> np.ndarray | None:
        """Read-only display access, distinct from an audited planner consumption."""
        return self._reading

    def drawn(self, box: SketchBox, shape: tuple[int, int]) -> np.ndarray:
        if (tuple(shape) != self.shape or box.rows != self.box.rows or box.cols != self.box.cols or
                box.px_per_m != self.box.px_per_m):
            raise ValueError("The planner requested a different observation grid or drawing box")
        if self._reading is None:
            raise RuntimeError("No validated camera observation is available")
        self.feedback_reads += 1
        self.feedback_log.append(dict(read=self.feedback_reads, snapshot=self.snapshots[-1]["index"],
                                      observation_sha256=self.snapshots[-1]["observation_sha256"],
                                      shape=list(self.shape)))
        return self._reading

    def held(self) -> TipState:
        # Known nominal grade, not the hidden physical deposition coefficient.
        return self._known_tip.state()

    def tray(self) -> tuple[TipState | None, ...]:
        return self.rig.ink.tray()

    def observe_rgb(self, image: np.ndarray) -> np.ndarray:
        reading = ArmCameraSource.on_grid(self.view.darkness(image, self.box),
                                         self.box.px_per_m, self.shape, SIGNED)
        if not np.isfinite(reading).all():
            raise ValueError("The paper observation contains non-finite darkness values")
        return reading

    def _air_steps(self, painter: np.ndarray, phase: str) -> Iterator[str]:
        if len(painter):
            yield from self._row_steps(painter, self.builder.yaw_of(painter), np.zeros(len(painter)), phase)

    def _row_steps(self, painter: np.ndarray, yaw: np.ndarray, depth: np.ndarray, phase: str,
                   stroke_indices: np.ndarray | None = None) -> Iterator[str]:
        world = self.cell.frame.to_world(painter)
        forces = press_force(self.cell, depth)
        commanded = np.empty(3)
        for index, (target, angle, planned_depth, force) in enumerate(zip(world, yaw, depth, forces, strict=True)):
            height = float(target[2] - self.cell.paper_top)
            commanded[:] = target
            commanded[2] = self._loop.commanded_z(float(target[2]), float(force), height)
            result = self.rig.ik.solve(commanded, PenIK.pen_down_quat(self.cell.canvas.pen_yaw + float(angle)),
                                       self._warm)
            self._warm = result.q
            self.rig.env.step(result.q)
            measured = self._loop.measured(self.rig.env.data)
            self._loop.after_step(self.rig.env.data, float(force), height)
            # Ground truth below is evaluation-only, after the controller update.
            tip = self.rig.ink.physical_tip(self.rig.env.data.site_xpos[self._site])
            actual_depth = max(0.0, self.physical_cell.physical_paper_top - float(tip[2]))
            owner = -1 if stroke_indices is None else int(stroke_indices[index])
            row = dict(step=len(self.trace), batch=self._batches, phase=phase,
                       stroke_index=self._strokes + owner if owner >= 0 else -1,
                       time_s=float(self.rig.env.data.time), planned_x_m=float(target[0]),
                       planned_y_m=float(target[1]), planned_z_m=float(target[2]),
                       commanded_z_m=float(commanded[2]), actual_x_m=float(tip[0]), actual_y_m=float(tip[1]),
                       actual_z_m=float(tip[2]), planned_depth_mm=float(planned_depth * 1000),
                       actual_depth_mm=actual_depth * 1000, target_force_N=float(force), measured_force_N=measured,
                       offset_mm=float((target[2] - commanded[2]) * 1000),
                       next_offset_mm=self._loop.offset * 1000, ik_converged=int(result.converged),
                       arm_contacts=int(self.rig.env.arm_contacts()))
            row.update({f"q{j}_rad": float(q) for j, q in enumerate(self.rig.env.data.qpos[self._joint_addresses])})
            self.trace.append(row)
            yield phase

    def _capture(self) -> None:
        # Invalidate first: extraction failure must never leave a stale fallback.
        self._reading = None
        self.latest_image = None
        self.renderer.upload_texture(self.rig.scene.paper_texture_id)
        image = self._sensor.apply(self.renderer.render(self.rig.env.data, CAM_HIGH))
        index = len(self.snapshots)
        names = dict(camera=f"camera_{index:02d}.png", observation=f"observed_{index:02d}.npy",
                     ink=f"ink_{index:02d}.npy", observation_image=f"observed_{index:02d}.png",
                     ink_image=f"ink_{index:02d}.png")
        if self.output is not None:
            # Preserve the real frame even if paper detection fails.
            Image.fromarray(image).save(self.output / names["camera"])
        reading = self.observe_rgb(image)
        camera_ink_mae = ink_mean = None
        if self.output is not None:
            # Truth is evaluation-only. Live viewing does not need this allocation.
            tone = self.box.crop(self.rig.ink.record().paper_tone).astype(np.float64)
            tone /= 255.0
            ink = sample_on_grid(tone, self.box.px_per_m, self.shape)
            np.save(self.output / names["observation"], reading, allow_pickle=False)
            np.save(self.output / names["ink"], ink, allow_pickle=False)
            for values, name in ((reading, names["observation_image"]), (ink, names["ink_image"])):
                Image.fromarray(255 - np.rint(255 * np.clip(values, 0, 1)).astype(np.uint8)).save(self.output / name)
            camera_ink_mae = float(np.abs(reading - ink).mean())
            ink_mean = float(ink.mean())
        else:
            names = dict.fromkeys(names)
        reading.setflags(write=False)
        image.setflags(write=False)
        self._reading = reading
        self.latest_image = image
        self.snapshots.append(dict(index=index, strokes=self._strokes, control_steps=len(self.trace),
                                   time_s=float(self.rig.env.data.time), **names,
                                   observation_sha256=hashlib.sha256(reading.tobytes()).hexdigest(),
                                   camera_ink_mae=camera_ink_mae,
                                   camera_mean=float(reading.mean()), ink_mean=ink_mean))

    def stats(self) -> dict:
        pressed = [row for row in self.trace if row["target_force_N"] > 0]
        error = [abs(row["target_force_N"] - row["measured_force_N"]) for row in pressed]
        return dict(control_steps=len(self.trace), simulated_seconds=float(self.rig.env.data.time),
                    strokes=self._strokes, batches=self._batches, feedback_reads=self.feedback_reads,
                    ik_nonconverged=sum(not row["ik_converged"] for row in self.trace),
                    arm_contact_steps=sum(row["arm_contacts"] > 0 for row in self.trace),
                    offset_limit_pressed_rows=sum(abs(row["next_offset_mm"]) >= self.settings.max_offset * 1000 - 1e-9
                                                  for row in pressed),
                    max_offset_mm=max((abs(row["next_offset_mm"]) for row in self.trace), default=0.0),
                    pressed_measured_force_mae_N=float(np.mean(error)) if error else 0.0)

    def save_trace(self) -> str:
        if self.output is None:
            raise RuntimeError("Artifact recording is disabled for this live source")
        if not self.trace:
            raise RuntimeError("No actual control rows have been executed")
        with (self.output / "trace.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.trace[0]))
            writer.writeheader()
            writer.writerows(self.trace)
        (self.output / "feedback_reads.json").write_text(
            json.dumps(self.feedback_log, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return "trace.csv"

    def close(self) -> None:
        self.renderer.close()
        self.rig.close()

"""Main-thread, single-control-step adapter for the original UR3Draw brush rig."""

from __future__ import annotations

import threading
from pathlib import Path

import mujoco
import numpy as np

from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.brush_planning.stroke_technique import TechniqueSettings
from ur3_draw.brush_planning.target_builder import DEFAULT_BEND_ANGLE_DEG, ArmLagSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell


class UR3Simulation:
    """Owns a real MuJoCo rig; the caller schedules ticks at 20 Hz and renders separately.

    All methods belong to the creating main thread, including state reads and cleanup.
    Runtime failures set ``status=error`` and are re-raised for the server to report.
    Only start/reset recover from that state. No episode camera history is allocated.
    """

    def __init__(self, root: Path) -> None:
        self._thread = threading.current_thread()
        if self._thread is not threading.main_thread():
            raise RuntimeError("UR3Simulation must be created on the main thread for OpenGL")
        self._closed = False
        self._status = "ready"
        self._error: str | None = None

        root = Path(root).resolve()
        brush = BrushConfig.load(root / "configs/brush.json")
        cell = Workcell(root, brush)
        arm_lag = ArmLagSettings(
            touch_dwell=5,
            landing_dwell=0,
            bend_dwell=0,
            bend_angle=float(np.radians(DEFAULT_BEND_ANGLE_DEG)),
            bend_window=0.006,
            bend_spacing=0.001,
        )
        glyph = GlyphSourceSet(root / "data/glyph_sources", ["makemeahanzi"], None).glyph(
            "makemeahanzi", "\u6c38"
        )
        planner = GlyphPlanner(
            cell, ADOPTED_MOTION, "direction", TechniqueSettings.default(), None, arm_lag
        )
        self._plan = planner.plan(glyph, planner.placement(0.07))
        painter = cell.canvas.canvas_map.to_ur3(self._plan.targets_burger)
        self._world = cell.frame.to_world(painter)
        self._quats = [PenIK.pen_down_quat(cell.canvas.pen_yaw + yaw) for yaw in self._plan.yaw]
        self._total_steps = len(self._world)
        if self._total_steps == 0:
            raise ValueError("The Yong glyph planner returned no control rows")

        # Direct raster indexing makes a current RGB image without copying ink records.
        self._ink_colors = np.empty((256, 3), dtype=np.uint8)
        self._ink_colors[:] = np.round(255.0 * np.asarray(brush.ink_rgb)).astype(np.uint8)
        self._ink_colors[0] = 255
        backend = cell.backend_config((360, 640), (240, 320))
        self._rig = DrawingRig.build(cell, capacity=1, backend=backend, tool="brush")
        try:
            if not isinstance(self._rig.ink, BrushInk):
                raise TypeError("The UR3 brush rig did not provide BrushInk")
            self._ink = self._rig.ink
            # Viewer-only framing: show both whole arms without changing source assets.
            model = self._rig.scene.arm_scene.model
            camera = model.camera(CAM_HIGH).id
            target = (np.asarray(cell.layout.left.pos) + np.asarray(cell.layout.right.pos)) / 2
            target += np.array([0.3, 0.0, 0.23])
            # Raise the original camera inside the backdrop, rather than looking through the cloth.
            camera_position = np.asarray(cell.layout.cam_high.lens) + np.array([0.0, 0.0, 0.55])
            backward = camera_position - target
            backward /= np.linalg.norm(backward)
            horizontal = np.cross(np.array([0.0, 0.0, 1.0]), backward)
            horizontal /= np.linalg.norm(horizontal)
            vertical = np.cross(backward, horizontal)
            rotation = np.column_stack((horizontal, vertical, backward))
            model.cam_pos[camera] = camera_position
            mujoco.mju_mat2Quat(model.cam_quat[camera], rotation.ravel())
            model.cam_fovy[camera] = 55.0
            right = self._rig.scene.arm_scene.right
            self._joint_addresses = right.qpos_adr
            self._tip_site = right.pen_tip_site_id
            bounds = np.stack((self._world[:, :2].min(axis=0) - 0.015,
                               self._world[:, :2].max(axis=0) + 0.015))
            pixels = self._ink.raster.world_to_px(bounds)
            start = np.maximum(np.floor(pixels[0]).astype(int), 0)
            stop = np.minimum(np.ceil(pixels[1]).astype(int), self._ink.raster.mask().shape)
            self._ink_crop = (slice(start[0], stop[0]), slice(start[1], stop[1]))
            first = self._rig.ik.solve_from_seeds(self._world[0], self._quats[0])
            if not first.converged:
                raise ValueError(f"Initial UR3 pen pose is unreachable: {first.pos_err:.6g} m error")
            if not np.all(np.isfinite(first.q)):
                raise FloatingPointError("The initial UR3 inverse-kinematics solution is not finite")
            self._initial_q = first.q
            self._reset()
        except Exception as error:
            self._fail(error)
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(f"Renderer cleanup also failed: {cleanup_error}")
            raise

    def _check_thread(self) -> None:
        if threading.current_thread() is not self._thread:
            raise RuntimeError("UR3Simulation may only be used on its creating main thread")

    def _check_open(self) -> None:
        self._check_thread()
        if self._closed:
            raise RuntimeError("UR3Simulation is closed")

    def _fail(self, error: Exception) -> None:
        self._status = "error"
        self._error = f"{type(error).__name__}: {error}"

    def _reset(self) -> None:
        self._rig.env.reset(self._initial_q)
        self._warm = self._initial_q
        self._step = 0
        self._stroke_index = -1
        self._tip_error_mm = self._tip_error(0)
        self._max_tip_error_mm = 0.0
        self._ik_nonconverged = 0
        self._contact_steps = 0
        self._ink_count_at_scan = 0
        self._ink_pixels = 0
        self._error = None
        self._status = "ready"

    def _tip_error(self, row: int) -> float:
        tip = self._rig.env.data.site_xpos[self._tip_site]
        error = float(np.linalg.norm(tip - self._world[row]) * 1000.0)
        if not np.isfinite(error):
            raise FloatingPointError("The simulated UR3 tip position is not finite")
        return error

    def command(self, action: str) -> None:
        """Start always resets; pause/resume only transition running/paused states.

        Pause/resume in ready, complete or error are no-ops, never implicit restarts.
        Reset clears the real ink texture and restores the initial physical pose.
        """
        self._check_open()
        if action not in ("start", "pause", "resume", "reset"):
            raise ValueError(f"Unknown UR3 action: {action!r}")
        try:
            if action in ("start", "reset"):
                self._reset()
                if action == "start":
                    self._status = "running"
            elif action == "pause" and self._status == "running":
                self._status = "paused"
            elif action == "resume" and self._status == "paused":
                self._status = "running"
        except Exception as error:
            self._fail(error)
            raise

    def tick(self) -> bool:
        """Execute exactly one planned control row when running; otherwise do nothing.

        env.step integrates the original 30 physics substeps (0.05 s), updates ink
        from the executed tip, and uploads its texture. It does not render cameras.
        """
        self._check_open()
        if self._status != "running":
            return False
        try:
            row = self._step
            result = self._rig.ik.solve(self._world[row], self._quats[row], self._warm)
            if not np.all(np.isfinite(result.q)):
                raise FloatingPointError(f"UR3 inverse kinematics returned nonfinite joints at row {row}")
            self._warm = result.q
            self._ik_nonconverged += int(not result.converged)
            self._rig.env.step(result.q)
            self._step += 1
            self._stroke_index = int(self._plan.stroke_index[row])
            self._tip_error_mm = self._tip_error(row)
            self._max_tip_error_mm = max(self._max_tip_error_mm, self._tip_error_mm)
            # Matches EpisodeMetrics: arm/table or arm/left-arm collisions, not brush contact.
            self._contact_steps += int(self._rig.env.arm_contacts() > 0)
            if self._step == self._total_steps:
                self._status = "complete"
            return True
        except Exception as error:
            self._fail(error)
            raise

    def state(self) -> dict[str, object]:
        """Return JSON-ready actual state; step counts successfully stepped plan rows.

        stroke_index is the last executed row's planned stroke (-1 in planned air).
        max_tip_error_mm and contact_steps cover executed control rows only.
        simulation_time_s is MuJoCo time, not wall time or a fabricated progress clock.
        """
        self._check_open()
        count = self._ink.count()
        if count != self._ink_count_at_scan:
            self._ink_pixels = int(np.count_nonzero(self._ink.raster.mask()))
            self._ink_count_at_scan = count
        return {
            "robot": "UR3",
            "engine_version": mujoco.__version__,
            "status": self._status,
            "step": self._step,
            "total_steps": self._total_steps,
            "strokes_total": len(self._plan.strokes),
            "stroke_index": self._stroke_index,
            "simulation_time_s": float(self._rig.env.data.time),
            "tip_error_mm": self._tip_error_mm,
            "max_tip_error_mm": self._max_tip_error_mm,
            "ik_nonconverged": self._ik_nonconverged,
            "contact_steps": self._contact_steps,
            "ink_pixels": self._ink_pixels,
            "joints_rad": self._rig.env.data.qpos[self._joint_addresses].tolist(),
            "error": self._error,
        }

    def render(self) -> dict[str, np.ndarray]:
        """Current camera RGBs and upright paper-mask RGB, with no frame history."""
        self._check_open()
        try:
            data = self._rig.env.data
            return {
                "overview": self._rig.renderer.render(data, CAM_HIGH),
                "wrist": self._rig.renderer.render(data, WRIST_CAMERA),
                # Raster rows are world +x, columns +y, matching upright glyph placement.
                "ink": self._ink_colors[self._ink.raster.mask()[self._ink_crop]],
            }
        except Exception as error:
            self._fail(error)
            raise

    def close(self) -> None:
        """Release the original renderer on its owning thread; safe to call twice."""
        self._check_thread()
        if not self._closed:
            try:
                self._rig.close()
            finally:
                self._closed = True

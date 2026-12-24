"""Executed colored-pencil pigment and real-camera RGB feedback.

This is an opacity-over approximation, not spectral pigment mixing, oil/fluid
physics or robotic tool changing. A virtual pigment selection changes only future
contact deposits and the pencil body's appearance. The original PencilInk update,
substeps, wear, contact radius, compliant holder and force mechanics stay intact.
No target/reference image is accepted anywhere in this module.

Each deposited graphite mass increment dg gives alpha = 1-exp(-8*dg/saturation).
RGB <- RGB + alpha*(pigment-RGB), so a lighter pigment can lighten an old mark.
The dimensionless coefficient 8 gives an estimated centerline opacity of 0.86
for a continuous 6 N pass with wear_coefficient=2500, radius=0.0006 m and
8000 raster pixels/m (mass about 0.25 per pixel). This is an illustrative coverage
choice for the 160 mm-tall portrait, not a measured colored-pencil calibration.
Camera blur, raster alignment, path overlap, speed and actual force affect coverage.

Camera observations are per-channel flat-field ratios against the real initial
blank camera capture, rectified with detected PaperView corners. They are RGB
reflectance estimates clipped to [0,1], not inverse-gamma/spectral measurements.
Only the execution ink's rgb_raster() exposes evaluation truth; it is never used
for the camera observation or supplied through drawn(). Artifact recording is
explicitly unsupported; the inherited live capture/audit path is unchanged.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import threading

import mujoco
import numpy as np
from scipy.ndimage import map_coordinates

from camera_feedback_runtime import CameraFeedbackSource, SENSOR_CONFIG
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.config.pencil_grade import PencilGrade
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.pencil.graphite_canvas import Deposit, GraphiteCanvas
from ur3_draw.runtime.drawing_rig import Workcell
from ur3_draw.runtime.ink_model import InkChange
from ur3_draw.runtime.pencil_ink import PencilInk
from ur3_draw.runtime.pencil_setup import PencilSetup
from ur3_draw.scene.scene_factory import DrawingScene
from ur3_draw.sketch_planning.drawing_source import sample_on_grid
from ur3_draw.sketch_planning.glide_target_builder import GlideTargetBuilder
from ur3_draw.sketch_planning.sketch_episode import SketchBox

PIGMENT_OPACITY = 8.0
LIFT_CLEARANCE_M = 1e-5
DEFAULT_COLOR = (0.1, 0.1, 0.11)


def _color(rgb) -> np.ndarray:
    value = np.asarray(rgb, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
        raise ValueError("Pigment color must be three finite RGB values in [0,1]")
    return value.copy()


class ColorGraphiteCanvas(GraphiteCanvas):
    """Graphite mass remains upstream-owned; pigment reads only local mass deltas."""

    def __init__(self, centre_xy: np.ndarray, size_xy: np.ndarray, px_per_m: float,
                 config: PencilConfig) -> None:
        super().__init__(centre_xy, size_xy, px_per_m, config)
        self._rgb = np.ones((*self.shape, 3), dtype=np.float32)
        self._rgb_view = self._rgb.view()
        self._rgb_view.setflags(write=False)
        self._color = np.array(DEFAULT_COLOR)

    def rgb_raster(self) -> np.ndarray:
        """Read-only live evaluation view, raster rows world +x, columns world +y."""
        return self._rgb_view

    @property
    def color_rgb(self) -> tuple[float, float, float]:
        return tuple(float(v) for v in self._color)

    def set_color(self, rgb) -> None:
        """Low-level material selection; ColorPencilInk enforces the lift boundary."""
        self._color = _color(rgb)

    def reset(self) -> None:
        super().reset()
        self._rgb.fill(1.0)
        self._color[:] = DEFAULT_COLOR

    def deposit(self, centre_xy: np.ndarray, force: float, slide: float,
                grade: PencilGrade, radius: float) -> Deposit:
        # Snapshot only the contact disc's bounding window, never the full raster.
        # Taking the exact upstream mass difference preserves its edge loss,
        # min_slide, grade, radius and force behavior without a second mass model.
        p = self.world_to_px(np.asarray(centre_xy, dtype=float).reshape(2))
        reach = radius * self._scale
        lo = np.maximum(np.ceil(p - reach - 0.5).astype(np.int64), 0)
        hi = np.minimum(np.floor(p + reach - 0.5).astype(np.int64) + 1, self.shape)
        before = None
        if np.all(hi > lo):
            before = self._graphite[lo[0]:hi[0], lo[1]:hi[1]].copy()
        deposit = super().deposit(centre_xy, force, slide, grade, radius)
        rows, cols = deposit.rows, deposit.cols
        if rows.stop > rows.start and cols.stop > cols.start:
            delta = self._graphite[rows, cols] - before
            alpha = -np.expm1(-PIGMENT_OPACITY * delta / self._config.saturation_graphite)
            rgb = self._rgb[rows, cols]
            rgb += alpha[..., None] * (self._color - rgb)
        return deposit


class ColorPencilInk(PencilInk):
    """PencilInk subclass, preserving DrawingRig's real PencilContact dispatch."""

    def __init__(self, model: mujoco.MjModel, texture_id: int, pencil_geom_id: int,
                 tip_site_id: int, slot_geom_ids: tuple[int, ...], canvas: CanvasConfig,
                 frame: PainterFrame, config: PencilConfig, setup: PencilSetup) -> None:
        super().__init__(model, texture_id, pencil_geom_id, tip_site_id, slot_geom_ids,
                         canvas, frame, config, setup)
        origin = np.asarray(frame.origin_world, dtype=float)
        self._canvas = ColorGraphiteCanvas(origin[:2] + np.asarray(canvas.paper.centre_xy),
                                           np.asarray(canvas.paper.size_xy),
                                           config.paper_px_per_m, config)
        self.color_switches = 0
        self._show_color()

    def rgb_raster(self) -> np.ndarray:
        """Evaluation-only normalized RGB; never a planner observation."""
        return self._canvas.rgb_raster()

    @property
    def color_rgb(self) -> tuple[float, float, float]:
        return self._canvas.color_rgb

    def set_color(self, rgb) -> None:
        color = _color(rgb)
        if self._last_xy is None or self._last_depth >= -LIFT_CLEARANCE_M:
            raise RuntimeError("Virtual pigment changes require a physically lifted pencil")
        if np.array_equal(color, self._canvas._color):
            return
        self._canvas.set_color(color)
        self.color_switches += 1
        self._show_color()

    def reset(self) -> InkChange:
        changed = super().reset()
        self.color_switches = 0
        self._show_color()
        return changed

    def _show_color(self) -> None:
        self._body_rgba[:3] = self.color_rgb
        self._model.geom_rgba[self._geom] = self._body_rgba

    def _write_texels(self, rows: slice, cols: slice) -> None:
        # Same raster/texture orientation and bounded upload window as PencilInk.
        c0 = int(np.searchsorted(self._px_of_texel_col, rows.start, side="left"))
        c1 = int(np.searchsorted(self._px_of_texel_col, rows.stop - 1, side="right"))
        increasing = self._px_of_texel_row[::-1]
        height = len(increasing)
        r0 = height - int(np.searchsorted(increasing, cols.stop - 1, side="right"))
        r1 = height - int(np.searchsorted(increasing, cols.start, side="left"))
        if c1 <= c0 or r1 <= r0:
            return
        rgb = self._canvas.rgb_raster()[self._px_of_texel_col[None, c0:c1],
                                        self._px_of_texel_row[r0:r1, None]]
        self._texels[r0:r1, c0:c1] = np.rint(self._paper_texels[r0:r1, c0:c1] * rgb).astype(np.uint8)


class ColorFeedbackSource(CameraFeedbackSource):
    """Camera-only RGB feedback with virtual color changes at lifted boundaries.

    shape remains (H,W); drawn() and latest_observation return read-only (H,W,3)
    RGB float arrays. The parent owns capture cadence, failure invalidation,
    observation SHA-256, consumption audit, physics, force control and lifecycle.
    As with the parent, a source owns one episode; ink.reset() clears pigment,
    mass, texture, selected color and switch count on initial environment reset.
    """

    def __init__(self, planning_cell: Workcell, physical_cell: Workcell,
                 builder: GlideTargetBuilder, box: SketchBox, shape: tuple[int, int],
                 output: Path | None = None) -> None:
        if output is not None:
            raise ValueError("ColorFeedbackSource supports live output=None only; RGB recording is not implemented")
        self._blank_rgb_camera: np.ndarray | None = None
        self._blank_camera_sha256: str | None = None
        super().__init__(planning_cell, physical_cell, builder, box, shape, output=None)
        rows = np.arange(box.rows.start, box.rows.stop, dtype=float) + 0.5
        cols = np.arange(box.cols.start, box.cols.stop, dtype=float) + 0.5
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        self._box_grid = np.column_stack([rr.ravel(), cc.ravel()])
        self._box_shape = rr.shape

    def _make_ink(self, cell: Workcell, scene: DrawingScene) -> ColorPencilInk:
        if cell.pencil is None:
            raise ValueError("Color feedback needs a physical pencil configuration")
        return ColorPencilInk(scene.arm_scene.model, scene.paper_texture_id, scene.pencil_geom_id,
                              scene.arm_scene.right.pen_tip_site_id, scene.slot_geom_ids,
                              cell.physical_canvas, cell.frame, cell.pencil, cell.pencil_setup)

    @property
    def color_rgb(self) -> tuple[float, float, float]:
        return self.rig.ink.color_rgb

    @property
    def color_switches(self) -> int:
        return self.rig.ink.color_switches

    def set_color(self, rgb) -> None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Virtual pigment changes must run on the main physics thread")
        if not self._started:
            raise RuntimeError("Reset and lift the pencil before selecting a virtual color")
        tip = self.rig.ink.physical_tip(self.rig.env.data.site_xpos[self._site])
        if float(tip[2]) <= self.physical_cell.physical_paper_top + LIFT_CLEARANCE_M:
            raise RuntimeError("Virtual pigment changes require a physically lifted pencil")
        self.rig.ink.set_color(rgb)

    def observe_rgb(self, image: np.ndarray) -> np.ndarray:
        # PaperView's geometry only: do not invoke its grayscale PhotometricMap.
        transform = self.view.homography(self.view.corners(image))
        xy = transform(self._box_grid)
        coordinates = np.array([xy[:, 1] - 0.5, xy[:, 0] - 0.5])
        blank = self._blank_rgb_camera
        if blank is None:
            if self._batches:
                raise RuntimeError("RGB normalization requires an initial blank camera capture")
            blank = image
        reading = np.empty((*self.shape, 3), dtype=np.float64)
        for channel in range(3):
            flat = map_coordinates(blank[..., channel], coordinates, output=np.float64,
                                   order=1, mode="nearest")
            if not np.isfinite(flat).all() or np.any(flat <= 0):
                raise ValueError("Initial camera flat field has an invalid RGB channel inside the drawing box")
            values = map_coordinates(image[..., channel], coordinates, output=np.float64,
                                     order=1, mode="nearest")
            values /= flat
            reading[..., channel] = sample_on_grid(values.reshape(self._box_shape),
                                                  self.box.px_per_m, self.shape)
        if not np.isfinite(reading).all():
            raise ValueError("The RGB paper observation contains non-finite values")
        np.clip(reading, 0.0, 1.0, out=reading)
        if self._blank_rgb_camera is None:
            self._blank_rgb_camera = image.copy()
            self._blank_rgb_camera.setflags(write=False)
            self._blank_camera_sha256 = hashlib.sha256(image.tobytes()).hexdigest()
        return reading

    def metadata(self) -> dict:
        result = super().metadata()
        result.update(reading="RGB reflectance, clipped [0,1]", observation_channels=3,
                      color_rgb=list(self.color_rgb), color_switches=self.color_switches,
                      color_change="virtual pigment selection while physically lifted; no robotic tool change",
                      pigment_model="approximate opacity-over colored pencil; not oil/fluid or spectral physics",
                      pigment_opacity_coefficient=PIGMENT_OPACITY,
                      rgb_normalization="per-channel ratio to real initial blank camera capture",
                      blank_camera_sha256=self._blank_camera_sha256,
                      calibration_files={SENSOR_CONFIG: result["calibration_files"][SENSOR_CONFIG]})
        return result

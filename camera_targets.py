"""Named, reproducible targets for the live camera-feedback pencil viewer."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sketch_targets.target_image import TargetImage
    from ur3_draw.sketch_planning.loop_planner import LoopSettings

TARGET_NAMES = ("geometry", "mona-lisa", "mona-lisa-color")
MONA_LISA_FILE = Path(__file__).resolve().parent / "media" / "mona-lisa.jpg"


@dataclass(frozen=True)
class CameraDrawing:
    key: str
    title: str
    description: str
    target: TargetImage
    size_m: float
    settings: LoopSettings
    deposition_gain: float
    recommended_speed: float
    rgb: np.ndarray | None = None
    tip_radius_m: float | None = None


def load_drawing(name: str) -> CameraDrawing:
    if name == "geometry":
        from camera_feedback_experiment import BOX_SIZE_M, DEPOSITION_GAIN, make_target, planner_settings
        return CameraDrawing(name, "Geometry study", "Geometric calibration pattern",
                             make_target(), BOX_SIZE_M, planner_settings(), DEPOSITION_GAIN, 1.0)
    if name in ("mona-lisa", "mona-lisa-color"):
        from sketch_targets.image_file import FULL, ImageFileTarget
        from ur3_draw.sketch_planning.loop_planner import LoopSettings
        color = name == "mona-lisa-color"
        image = ImageFileTarget.load(MONA_LISA_FILE, 192 if color else 256, FULL)
        # Every pixel belongs to the composition: retain hands and landscape,
        # rather than segmenting the sitter or centre-cropping the portrait.
        target = replace(image, name="mona_lisa", subject=np.ones(image.shape, dtype=np.bool_))
        if color:
            from PIL import Image
            with Image.open(MONA_LISA_FILE) as original:
                resized = original.convert("RGB").resize(
                    (target.shape[1], target.shape[0]), Image.Resampling.LANCZOS)
                rgb = np.asarray(resized, dtype=np.float32) / 255.0
            rgb.setflags(write=False)
            settings = replace(LoopSettings.default(), steps=4, max_mark_diameter=0.0012, min_gain=0.002)
            return CameraDrawing(name, "Mona Lisa · Color",
                                 "Full composition · Pigment layers · Virtual color changes",
                                 target, 0.160, settings, 1.0, 8.0, rgb, 0.0006)
        return CameraDrawing(name, "Mona Lisa", "Full composition · Grayscale pencil",
                             target, 0.160, LoopSettings.default(), 1.0, 8.0)
    raise ValueError(f"Unknown camera target: {name!r}; choose from {TARGET_NAMES}")

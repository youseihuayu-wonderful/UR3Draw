"""Named, reproducible targets for the live camera-feedback pencil viewer."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sketch_targets.target_image import TargetImage
    from ur3_draw.sketch_planning.loop_planner import LoopSettings

TARGET_NAMES = ("geometry", "mona-lisa")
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


def load_drawing(name: str) -> CameraDrawing:
    if name == "geometry":
        from camera_feedback_experiment import BOX_SIZE_M, DEPOSITION_GAIN, make_target, planner_settings
        return CameraDrawing(name, "Geometry study", "Geometric calibration pattern",
                             make_target(), BOX_SIZE_M, planner_settings(), DEPOSITION_GAIN, 1.0)
    if name == "mona-lisa":
        from sketch_targets.image_file import FULL, ImageFileTarget
        from ur3_draw.sketch_planning.loop_planner import LoopSettings
        image = ImageFileTarget.load(MONA_LISA_FILE, 256, FULL)
        # Every pixel belongs to the composition: retain hands and landscape,
        # rather than segmenting the sitter or centre-cropping the portrait.
        target = replace(image, name="mona_lisa", subject=np.ones(image.shape, dtype=np.bool_))
        return CameraDrawing(name, "Mona Lisa", "Full composition · Grayscale pencil",
                             target, 0.160, LoopSettings.default(), 1.0, 8.0)
    raise ValueError(f"Unknown camera target: {name!r}; choose from {TARGET_NAMES}")

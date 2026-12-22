#!/usr/bin/env python3
"""Render camera-feedback figures from saved schema-version-1 data, without physics."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXT = "#17212b"
MUTED = "#556574"
GRID = "#dce2e7"
OFF = "#bd432d"
ON = "#2166ac"
CASE_TITLES = {
    "model_planned": "Model-planned execution",
    "camera_feedback": "Camera-feedback execution",
}
SCORE_KEYS = ("ink_mae", "ink_blurred_mae", "camera_mae", "camera_blurred_mae")


@dataclass
class Snapshot:
    record: dict[str, Any]
    camera: Path
    ink: np.ndarray
    observation: np.ndarray


@dataclass
class Case:
    identifier: str
    snapshots: list[Snapshot]
    metrics: dict[str, float]
    execution: dict[str, Any]

    @property
    def title(self) -> str:
        return CASE_TITLES[self.identifier]

    @property
    def color(self) -> str:
        return OFF if self.identifier == "model_planned" else ON


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _number(value: Any, name: str, *, nonnegative: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise ValueError(f"{name} must be finite" + (" and nonnegative" if nonnegative else ""))
    return result


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _artifact(root: Path, name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Artifact must be relative to its data directory: {name}")
    result = root / path
    if not result.is_file():
        raise FileNotFoundError(result)
    return result


def _array(path: Path, shape: tuple[int, int]) -> np.ndarray:
    array = np.load(path, allow_pickle=False)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"Expected a finite numeric grid with shape {shape}: {path}")
    return array


def _load(output: Path) -> tuple[dict[str, Any], Image.Image, np.ndarray, list[Case]]:
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if summary["schema_version"] != 1:
        raise ValueError("Only camera-feedback schema_version 1 is supported")
    protocol = summary["protocol"]
    if protocol["sensor_enabled"] is not True:
        raise ValueError("Camera-feedback reports require sensor-enabled observations")
    shape = tuple(_count(v, "grid_shape") for v in protocol["grid_shape"])
    camera_shape = tuple(_count(v, "camera_size") for v in protocol["camera_size"])
    if len(shape) != 2 or min(shape) == 0 or len(camera_shape) != 2 or min(camera_shape) == 0:
        raise ValueError("grid_shape and camera_size must be positive [height, width] pairs")
    for key in ("blur_sigma_mm", "box_size_mm", "deposition_gain"):
        _number(protocol[key], key)
    goal = _array(_artifact(output, summary["goal_array"]), shape)
    with Image.open(_artifact(output, summary["input_image"])) as source:
        input_image = source.convert("RGB")
    cases_by_id = {case["id"]: case for case in summary["cases"]}
    if len(summary["cases"]) != 2 or set(cases_by_id) != set(CASE_TITLES):
        raise ValueError("Expected exactly model_planned and camera_feedback cases")
    cases = []
    for identifier in CASE_TITLES:
        data = cases_by_id[identifier]
        directory = Path(data["directory"])
        if directory.is_absolute() or ".." in directory.parts:
            raise ValueError("Case directory must be relative to the report directory")
        root = output / directory
        snapshots = []
        previous = (0, 0, 0.0)
        for index, record in enumerate(data["snapshots"]):
            if _count(record["index"], "snapshot index") != index:
                raise ValueError("Snapshot indices must start at zero and increase by one")
            progress = (_count(record["strokes"], "strokes"),
                        _count(record["control_steps"], "control_steps"),
                        _number(record["time_s"], "time_s"))
            if any(current < prior for current, prior in zip(progress, previous, strict=True)):
                raise ValueError("Snapshot strokes, steps and simulated time must be nondecreasing")
            if index == 0 and progress[0] != 0:
                raise ValueError("Snapshot zero must precede the drawing strokes")
            previous = progress
            for key in SCORE_KEYS:
                _number(record[key], key)
            camera = _artifact(root, record["camera"])
            with Image.open(camera) as image:
                if image.size != (camera_shape[1], camera_shape[0]) or image.mode != "RGB":
                    raise ValueError(f"Expected saved sensor RGB with the declared camera size: {camera}")
                image.verify()
            snapshots.append(Snapshot(
                record, camera,
                _array(_artifact(root, record["ink"]), shape),
                _array(_artifact(root, record["observation"]), shape),
            ))
        if not snapshots:
            raise ValueError(f"No saved snapshots for {identifier}")
        metrics = {key: _number(data["metrics"][f"final_{key}"], f"final_{key}") for key in SCORE_KEYS}
        for key, value in metrics.items():
            if not math.isclose(value, snapshots[-1].record[key], rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"Final metrics disagree with the last snapshot: {identifier}/{key}")
        execution = data["execution"]
        if (_count(execution["batches"], "batches") != len(snapshots) - 1 or
                _count(execution["strokes"], "strokes") != snapshots[-1].record["strokes"]):
            raise ValueError(f"Execution totals disagree with saved snapshots: {identifier}")
        _number(execution["simulated_seconds"], "simulated_seconds")
        cases.append(Case(identifier, snapshots, metrics, execution))
    return summary, input_image, goal, cases


def _darkness(array: np.ndarray) -> Image.Image:
    # A single fixed mapping for the goal, actual ink and signed sensor reading.
    # Only display pixels are clipped; scores always come from saved metrics.
    return Image.fromarray(np.rint((1.0 - np.clip(array, 0.0, 1.0)) * 255).astype(np.uint8)).convert("RGB")


def _fit(canvas: Image.Image, image: Image.Image, box: tuple[int, int, int, int],
         *, pixels: bool = False) -> None:
    left, top, width, height = box
    scale = min(width / image.width, height / image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    resized = image.resize(size, Image.Resampling.NEAREST if pixels else Image.Resampling.LANCZOS)
    position = (left + (width - size[0]) // 2, top + (height - size[1]) // 2)
    canvas.paste(resized, position)
    ImageDraw.Draw(canvas).rectangle(
        (position[0], position[1], position[0] + size[0] - 1, position[1] + size[1] - 1), outline=GRID)


def _text(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
          size: int = 18, color: str = TEXT, anchor: str | None = None) -> None:
    draw.text(xy, text, font=font(size), fill=color, anchor=anchor)


def _scale(canvas: Image.Image, x: int, y: int, width: int = 200) -> None:
    ramp = np.linspace(255, 0, width).round().astype(np.uint8)[None, :]
    bar = Image.fromarray(ramp).resize((width, 14)).convert("RGB")
    canvas.paste(bar, (x, y))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((x, y, x + width - 1, y + 13), outline=GRID)
    _text(draw, (x, y + 19), "0 = white", 14, MUTED)
    _text(draw, (x + width, y + 19), "1 = black", 14, MUTED, "rt")


def _comparison(output: Path, summary: dict[str, Any], input_image: Image.Image,
                goal: np.ndarray, cases: list[Case]) -> None:
    canvas = Image.new("RGB", (1200, 1150), "white")
    draw = ImageDraw.Draw(canvas)
    protocol = summary["protocol"]
    sigma = protocol["blur_sigma_mm"]
    _text(draw, (24, 18), "UR3 pencil: camera-feedback comparison", 28)
    _text(draw, (24, 58), "Simulated execution | force feedback enabled in both conditions | shared planner goal", 18, MUTED)
    _text(draw, (24, 86),
          f"Physical deposition gain: {protocol['deposition_gain']:g} of nominal | drawing box: {protocol['box_size_mm']:g} mm", 17, MUTED)
    _text(draw, (24, 119), "Reference images", 21)
    for row, case in enumerate(cases):
        y = 162 + row * 410
        snapshot = case.snapshots[-1]
        reference_title = "Input image (not the score reference)" if row == 0 else "Planner tone goal (score reference)"
        _text(draw, (24, y), reference_title, 18)
        _fit(canvas, input_image if row == 0 else _darkness(goal), (24, y + 32, 336, 276), pixels=True)
        _text(draw, (408, y - 37), case.title, 22, case.color)
        _text(draw, (408, y), "Actual ink: simulation truth", 18)
        _text(draw, (804, y), "Measured camera reading", 18)
        _fit(canvas, _darkness(snapshot.ink), (408, y + 32, 336, 276), pixels=True)
        _fit(canvas, _darkness(snapshot.observation), (804, y + 32, 336, 276), pixels=True)
        for x, prefix in ((408, "ink"), (804, "camera")):
            _text(draw, (x, y + 317), f"Raw MAE: {case.metrics[f'{prefix}_mae']:.4f}", 18)
            _text(draw, (x, y + 342),
                  f"Blurred MAE: {case.metrics[f'{prefix}_blurred_mae']:.4f}", 18)
    _text(draw, (24, 975), "Common darkness scale", 17)
    _scale(canvas, 24, 1003)
    _text(draw, (270, 975), f"MAE: unitless darkness error vs planner goal; Gaussian blur sigma = {sigma:g} mm.", 17, MUTED)
    _text(draw, (270, 1002), "Display clips darkness to [0, 1]; saved signed sensor values are used for scoring.", 17, MUTED)
    for row, case in enumerate(cases):
        final = case.snapshots[-1].record
        _text(draw, (24, 1082 + row * 29),
              f"{case.title}: {case.execution['batches']} batches, {final['strokes']} strokes, "
              f"{case.execution['simulated_seconds']:.2f} simulated s.", 17, case.color)
    canvas.save(output / "camera_comparison.png")


def _convergence(output: Path, summary: dict[str, Any], cases: list[Case]) -> None:
    canvas = Image.new("RGB", (1200, 980), "white")
    draw = ImageDraw.Draw(canvas)
    sigma = summary["protocol"]["blur_sigma_mm"]
    _text(draw, (24, 18), "Batch convergence against the planner tone goal", 28)
    _text(draw, (24, 58), "Saved post-batch observations, including the initial blank-paper capture", 18, MUTED)
    for row, case in enumerate(cases):
        y = 98 + row * 28
        draw.line((24, y + 10, 54, y + 10), fill=case.color, width=3)
        _text(draw, (65, y),
              f"{case.title}: {case.execution['strokes']} strokes / {case.execution['batches']} batches", 18, case.color)
    max_strokes = max(case.snapshots[-1].record["strokes"] for case in cases)
    x_max = max(1, max_strokes)
    maximum = max(snapshot.record[key] for case in cases for snapshot in case.snapshots for key in SCORE_KEYS)
    if maximum == 0:
        y_max = 1.0
    else:
        base = 10 ** math.floor(math.log10(maximum / 4))
        step = next(multiplier * base for multiplier in (1, 2, 5, 10) if multiplier * base >= maximum / 4)
        y_max = math.ceil(maximum / step) * step
    panels = (
        ("Actual ink / raw MAE", "ink_mae"),
        ("Measured camera / raw MAE", "camera_mae"),
        (f"Actual ink / blurred MAE (sigma {sigma:g} mm)", "ink_blurred_mae"),
        (f"Measured camera / blurred MAE (sigma {sigma:g} mm)", "camera_blurred_mae"),
    )
    for index, (title, key) in enumerate(panels):
        column, row = index % 2, index // 2
        left, right = 85 + column * 590, 565 + column * 590
        top, bottom = 240 + row * 320, 447 + row * 320
        _text(draw, (left, top - 61), title, 20)
        _text(draw, (left, top - 30), "Mean absolute error (unitless darkness)", 16, MUTED)
        for value in np.linspace(0, y_max, 5):
            y = bottom - float(value) / y_max * (bottom - top)
            draw.line((left, y, right, y), fill=GRID)
            _text(draw, (left - 9, y), f"{value:.3g}", 15, MUTED, "rm")
        for value in np.unique(np.rint(np.linspace(0, x_max, min(6, x_max + 1))).astype(int)):
            x = left + int(value) / x_max * (right - left)
            draw.line((x, top, x, bottom), fill=GRID)
            _text(draw, (x, bottom + 10), str(value), 15, MUTED, "mt")
        _text(draw, ((left + right) / 2, bottom + 38), "Cumulative executed drawing strokes", 16, MUTED, "mt")
        for case in cases:
            points = [(left + snapshot.record["strokes"] / x_max * (right - left),
                       bottom - snapshot.record[key] / y_max * (bottom - top))
                      for snapshot in case.snapshots]
            if len(points) > 1:
                draw.line(points, fill=case.color, width=3)
            for x, y in points:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=case.color)
        draw.rectangle((left, top, right, bottom), outline=GRID)
    _text(draw, (24, 855), "All panels share the same x and y scales; each curve ends at its actual executed stroke count.", 18, MUTED)
    _text(draw, (24, 884), "Dots are saved batch captures. Connecting lines are visual guides, not continuous measurements.", 18, MUTED)
    _text(draw, (24, 913), "Actual ink is scoring-only truth; only the camera-feedback case returns measured images to planning.", 18, MUTED)
    _text(draw, (24, 942), "Model-planned execution uses offline iterative planning, without measured camera corrections.", 18, MUTED)
    canvas.save(output / "camera_convergence.png")


def _progress(output: Path, summary: dict[str, Any], goal: np.ndarray, case: Case) -> None:
    goal_image = _darkness(goal)
    frames = []
    total_batches = len(case.snapshots) - 1
    sigma = summary["protocol"]["blur_sigma_mm"]
    # One fixed GIF palette preserves the same grayscale in every frame.
    # Its 64 gray levels include exact white and black; remaining entries hold
    # the report's text and accent colors, rather than per-frame normalization.
    palette = []
    for value in np.rint(np.linspace(0, 255, 64)).astype(int):
        palette.extend((int(value), int(value), int(value)))
    for red in (0, 51, 102, 153, 204, 255):
        for green in (0, 51, 102, 153, 204, 255):
            for blue in (0, 85, 170, 255):
                palette.extend((red, green, blue))
    for color in (TEXT, MUTED, GRID, OFF, ON):
        palette.extend(tuple(int(color[index:index + 2], 16) for index in (1, 3, 5)))
    palette.extend([0] * (768 - len(palette)))
    palette_image = Image.new("P", (1, 1))
    palette_image.putpalette(palette)
    for snapshot in case.snapshots:
        record = snapshot.record
        canvas = Image.new("RGB", (960, 748), "white")
        draw = ImageDraw.Draw(canvas)
        _text(draw, (24, 16), "Camera feedback: simulated batch snapshots", 25)
        _text(draw, (24, 53), "Discrete survey-pose captures; not continuous robot motion or hardware footage.", 17, MUTED)
        label = "Initial blank-paper capture" if record["index"] == 0 else f"After batch {record['index']} of {total_batches}"
        _text(draw, (24, 85), f"{label} | {record['strokes']} cumulative strokes", 21, ON)
        _text(draw, (24, 123), "Saved post-sensor RGB camera image", 18)
        with Image.open(snapshot.camera) as camera:
            _fit(canvas, camera, (24, 153, 650, 397))
        _text(draw, (710, 123), "Planner tone goal", 17)
        _fit(canvas, goal_image, (710, 151, 226, 169), pixels=True)
        _text(draw, (710, 343), "Camera reading", 17)
        _fit(canvas, _darkness(snapshot.observation), (710, 371, 226, 169), pixels=True)
        _text(draw, (24, 575),
              f"Capture time: {record['time_s']:.2f} simulated s | control steps: {record['control_steps']}", 18)
        _text(draw, (24, 607),
              f"Camera MAE: {record['camera_mae']:.4f} raw / {record['camera_blurred_mae']:.4f} blurred", 18)
        _text(draw, (24, 637),
              f"Errors vs planner goal; unitless darkness; Gaussian blur sigma = {sigma:g} mm.", 17, MUTED)
        _text(draw, (24, 676), "Playback: 0.9 s per snapshot, not simulated elapsed time.", 17, MUTED)
        _text(draw, (24, 704), "Insets use fixed [0, 1] darkness; signed readings are clipped only for display.", 16, MUTED)
        _scale(canvas, 710, 568, 226)
        frames.append(canvas.quantize(palette=palette_image, dither=Image.Dither.NONE))
    try:
        frames[0].save(output / "camera_progress.gif", save_all=True, append_images=frames[1:],
                       duration=900, loop=0, disposal=2, optimize=False)
    finally:
        for frame in frames:
            frame.close()


def render_report(output: Path) -> None:
    """Write comparison/convergence PNGs and a batch-snapshot GIF from saved data.

    Required inputs are summary.json (schema 1), its input_image and goal_array,
    and each snapshot's RGB camera image, ink and observation NPY grids. Scores
    and execution counts must be present and agree with the final snapshot.
    No simulator, image previews, trace CSVs or planning code are imported.
    """
    output = Path(output)
    summary, input_image, goal, cases = _load(output)
    _comparison(output, summary, input_image, goal, cases)
    _convergence(output, summary, cases)
    _progress(output, summary, goal, next(case for case in cases if case.identifier == "camera_feedback"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Existing camera-feedback experiment output directory")
    render_report(parser.parse_args().output)

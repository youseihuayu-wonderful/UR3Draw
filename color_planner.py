"""Camera-residual colored-pencil hatching with virtual, between-batch color changes.

The finite palette uses the entire RGB reference, without subject cropping. Its
opacity-over RGB prediction is only a stroke-selection approximation, not physical
pigment mixing, oil simulation, or robotic tool changing. Only source.drawn()
provides observations; no predicted painting is substituted for camera feedback.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.sketch_planning.glide_target_builder import GlideTargetBuilder
from ur3_draw.sketch_planning.sketch_episode import SketchBox
from ur3_draw.sketch_planning.sketch_planner import HATCH, SketchStroke, SketchStrokes

if TYPE_CHECKING:
    from ur3_draw.runtime.drawing_rig import Workcell
    from ur3_draw.sketch_planning.loop_planner import LoopSettings

PALETTE_SIZE = 16
BATCH_STROKES = 64
# A selection heuristic for the spatially filtered appearance of a strong pass.
# Actual deposition and its camera appearance remain the source's responsibility.
PREDICTED_OPACITY = 0.65


def _rgb(value: np.ndarray) -> np.ndarray:
    image = np.asarray(value)
    if (image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1
            or not np.issubdtype(image.dtype, np.number)
            or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1):
        raise ValueError("Expected a nonempty finite H,W,3 RGB image normalized to [0, 1]")
    return image


def palette_for(rgb: np.ndarray) -> np.ndarray:
    """Return up to 16 reproducible float32 colors from the whole normalized image.

    Weighted median cuts of a 5-bit RGB histogram retain small color regions
    without random sampling. Each output color is the mean of original pixels,
    not a bin-center color. Uniform inputs naturally need only one pencil color.
    """
    pixels = _rgb(rgb).reshape(-1, 3)
    quantized = np.minimum((pixels * 32).astype(np.int32), 31)
    keys = quantized[:, 0] * 1024 + quantized[:, 1] * 32 + quantized[:, 2]
    counts = np.bincount(keys, minlength=32768)
    occupied = np.flatnonzero(counts)
    weights = counts[occupied]
    colors = np.column_stack([
        np.bincount(keys, weights=pixels[:, channel], minlength=32768)[occupied] / weights
        for channel in range(3)
    ])
    boxes = [np.arange(len(occupied))]
    while len(boxes) < PALETTE_SIZE:
        choice = None
        best = -1.0
        for index, box in enumerate(boxes):
            if len(box) < 2:
                continue
            w = weights[box]
            mean = np.average(colors[box], axis=0, weights=w)
            variance = np.sum((colors[box] - mean) ** 2 * w[:, None], axis=0)
            axis = int(np.argmax(variance))
            if variance[axis] > best:
                choice = (index, axis)
                best = variance[axis]
        if choice is None:
            break
        index, axis = choice
        box = boxes.pop(index)
        ordered = box[np.argsort(colors[box, axis], kind="stable")]
        split = int(np.searchsorted(np.cumsum(weights[ordered]), weights[ordered].sum() / 2)) + 1
        split = min(split, len(ordered) - 1)
        boxes.extend((ordered[:split], ordered[split:]))
    palette = np.array([np.average(colors[box], axis=0, weights=weights[box]) for box in boxes],
                       dtype=np.float32)
    # Explicit ordering, independent of the sequence of median cuts.
    return palette[np.lexsort((palette[:, 2], palette[:, 1], palette[:, 0]))]


def _regions(goal: np.ndarray, palette: np.ndarray) -> np.ndarray:
    labels = np.zeros(goal.shape[:2], dtype=np.int16)
    best = np.full(goal.shape[:2], np.inf, dtype=np.float32)
    for index, color in enumerate(palette):
        distance = np.sum((goal - color) ** 2, axis=2)
        nearer = distance < best
        labels[nearer] = index
        best[nearer] = distance[nearer]
    return labels


def _benefit(goal: np.ndarray, observed: np.ndarray, pigments: np.ndarray) -> np.ndarray:
    """Per-pixel RGB squared-error reduction under approximate opacity blending."""
    residual = observed - goal
    change = PREDICTED_OPACITY * (pigments - observed)
    return -np.mean(2 * residual * change + change * change, axis=2)


@dataclass
class _Scanline:
    points: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    used: np.ndarray


@dataclass(frozen=True)
class _Candidate:
    line: int
    start: int
    stop: int
    color: int
    score: float


def _scanlines(shape: tuple[int, int], placement: GlyphPlacement, spacing: float,
               angle: float, inset: float, phase: float) -> list[_Scanline]:
    """Parallel pixel-sampled hatches, preserving rectangular image aspect.

    The inset reserves room for the upstream builder's extended landing/lift
    tails and the pencil footprint, including at diagonal canvas boundaries.
    """
    extent = placement.size * np.asarray(shape, dtype=float) / max(shape)
    lower = np.full(2, inset)
    upper = extent - inset
    if np.any(upper <= lower):
        return []
    theta = np.deg2rad(angle)
    tangent = np.array([np.cos(theta), np.sin(theta)])
    normal = np.array([-tangent[1], tangent[0]])
    corners = np.array([[lower[0], lower[1]], [lower[0], upper[1]],
                        [upper[0], lower[1]], [upper[0], upper[1]]])
    limits = corners @ normal
    pitch = placement.size / max(shape)
    sample_step = min(pitch * 0.65, spacing / 2)
    lines = []
    for offset in np.arange(limits.min() + phase * spacing, limits.max(), spacing):
        base = normal * offset
        lo, hi = -np.inf, np.inf
        for axis in range(2):
            if abs(tangent[axis]) < 1e-12:
                if not lower[axis] <= base[axis] <= upper[axis]:
                    lo, hi = 1.0, 0.0
                    break
            else:
                ends = (np.array([lower[axis], upper[axis]]) - base[axis]) / tangent[axis]
                lo, hi = max(lo, ends.min()), min(hi, ends.max())
        if hi <= lo:
            continue
        count = max(2, int(np.ceil((hi - lo) / sample_step)) + 1)
        local = base + np.linspace(lo, hi, count)[:, None] * tangent
        pixels = np.clip(np.floor(local / pitch).astype(np.int32), 0, np.asarray(shape) - 1)
        lines.append(_Scanline(local + placement.top_left_xy, pixels[:, 0], pixels[:, 1],
                               np.zeros(count, dtype=bool)))
    return lines


def _select(lines: list[_Scanline], labels: np.ndarray, benefit: np.ndarray,
            threshold: float, min_line: float, limit: int) -> list[_Candidate]:
    """Rebuild region segments and rank a single-color batch from current pixels."""
    if limit <= 0:
        return []
    by_color: dict[int, list[_Candidate]] = {}
    for index, line in enumerate(lines):
        gain = benefit[line.rows, line.cols]
        colors = np.where((gain > threshold) & ~line.used, labels[line.rows, line.cols], -1)
        edges = np.r_[0, np.flatnonzero(colors[1:] != colors[:-1]) + 1, len(colors)]
        for start, stop in zip(edges[:-1], edges[1:]):
            color = int(colors[start])
            if color < 0 or stop - start < 2:
                continue
            length = float(np.linalg.norm(line.points[stop - 1] - line.points[start]))
            if length < min_line:
                continue
            score = float(np.mean(gain[start:stop])) * length
            by_color.setdefault(color, []).append(_Candidate(index, int(start), int(stop), color, score))
    best: list[_Candidate] = []
    best_score = -1.0
    for candidates in by_color.values():
        candidates.sort(key=lambda item: -item.score)
        selected = candidates[:limit]
        score = sum(item.score for item in selected)
        if score > best_score:
            best, best_score = selected, score
    return best


def _ordered(points: list[np.ndarray], previous: np.ndarray | None) -> list[np.ndarray]:
    """Nearest-end ordering for one small batch; reverse hatches when useful."""
    remaining = np.array(points)
    ordered = []
    position = remaining[0, 0] if previous is None else previous
    available = np.ones(len(points), dtype=bool)
    for _ in points:
        distances = np.sum((remaining - position) ** 2, axis=2)
        distances[~available] = np.inf
        index, end = np.unravel_index(np.argmin(distances), distances.shape)
        stroke = remaining[index] if end == 0 else remaining[index, ::-1]
        ordered.append(stroke)
        available[index] = False
        position = stroke[-1]
    return ordered


class ColorPlanner:
    """Whole-image, finite-palette hatches replanned after every real camera batch.

    ``steps`` is the number of color passes; ``max_strokes`` is a global budget.
    ``motion``, ``glide``, spacing, turns, minimum line length and strongest force
    retain their upstream meaning. No contour/subject mask or grayscale remapping
    is applied. Two consecutive non-improving batches stop an unresponsive run
    when ``min_gain > 0``. Virtual colors change only after a surveyed observation.
    """

    def __init__(self, settings: LoopSettings, pencil: PencilConfig,
                 cell: Workcell, source) -> None:
        if settings.steps < 0 or settings.max_strokes < 0:
            raise ValueError("Color pass count and global stroke budget must be nonnegative")
        if (settings.spacing_min <= 0 or settings.spacing_max <= 0 or settings.min_line <= 0
                or settings.margin < 0 or settings.min_gain < 0 or not settings.turns
                or not settings.forces or settings.forces[-1] <= 0):
            raise ValueError("Positive spacing, minimum length, force and turns; nonnegative thresholds required")
        self.settings = settings
        self.pencil = pencil
        self.cell = cell
        self.source = source
        self.builder = GlideTargetBuilder(cell.canvas, pencil, settings.motion,
                                          settings.forces[-1], settings.glide)

    def plan(self, rgb: np.ndarray, placement: GlyphPlacement) -> SketchStrokes:
        image = _rgb(rgb)
        if (not np.isfinite(placement.size) or placement.size <= 0
                or np.shape(placement.top_left_xy) != (2,)
                or not np.isfinite(placement.top_left_xy).all()):
            raise ValueError("A positive finite placement size and finite top-left xy are required")
        goal = np.array(image, dtype=np.float32, copy=True)
        goal.setflags(write=False)
        s = self.settings
        shape = goal.shape[:2]
        palette = palette_for(goal)
        labels = _regions(goal, palette)
        pigments = palette[labels]
        box = SketchBox(self.cell, self.pencil, placement, shape)
        self.source.request("goal", goal)
        self.source.reset()
        observed = self._observation(box, shape)
        strokes: list[SketchStroke] = []
        position = None
        non_improving = 0
        stop = False
        for layer in range(s.steps):
            if len(strokes) >= s.max_strokes:
                break
            fraction = layer / max(1, s.steps - 1)
            spacing = s.spacing_max * (s.spacing_min / s.spacing_max) ** fraction
            lines = _scanlines(shape, placement, spacing,
                               s.background_deg + s.turns[layer % len(s.turns)],
                               s.glide.extend + self.pencil.tip_radius,
                               (0.5 + layer * 0.38196601125) % 1.0)
            while len(strokes) < s.max_strokes:
                benefit = _benefit(goal, observed, pigments)
                selected = _select(lines, labels, benefit, max(1e-7, s.margin ** 2),
                                   s.min_line, min(BATCH_STROKES, s.max_strokes - len(strokes)))
                if not selected:
                    break
                endpoints = []
                rows, cols = [], []
                for candidate in selected:
                    line = lines[candidate.line]
                    start, end = candidate.start, candidate.stop
                    endpoints.append(line.points[[start, end - 1]])
                    line.used[start:end] = True
                    rows.append(line.rows[start:end])
                    cols.append(line.cols[start:end])
                rr, cc = np.concatenate(rows), np.concatenate(cols)
                before = float(np.mean(np.abs(observed[rr, cc] - goal[rr, cc])))
                batch = tuple(SketchStroke(kind=HATCH, layer=layer, points=points,
                                          forces=(s.forces[-1],))
                              for points in _ordered(endpoints, position))
                color = palette[selected[0].color].copy()
                color.setflags(write=False)
                # drawn() has completed the source's survey before any color change.
                self.source.set_color(color)
                self.source.add(self.builder.build(SketchStrokes(
                    strokes=batch, max_strokes=s.max_strokes, spacing_scale=1.0, dropped_contours=0)))
                strokes.extend(batch)
                position = batch[-1].points[-1]
                observed = self._observation(box, shape)
                after = float(np.mean(np.abs(observed[rr, cc] - goal[rr, cc])))
                if s.min_gain > 0:
                    non_improving = non_improving + 1 if before - after < s.min_gain else 0
                    if non_improving >= 2:
                        stop = True
                        break
            if stop:
                break
        return SketchStrokes(strokes=tuple(strokes), max_strokes=s.max_strokes,
                             spacing_scale=1.0, dropped_contours=0)

    def _observation(self, box: SketchBox, shape: tuple[int, int]) -> np.ndarray:
        observation = _rgb(self.source.drawn(box, shape))
        if observation.shape[:2] != shape:
            raise ValueError(f"Camera RGB shape {observation.shape[:2]} does not match target {shape}")
        return observation

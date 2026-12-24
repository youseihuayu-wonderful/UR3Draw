#!/usr/bin/env python3
"""Small deterministic planner checks; no MuJoCo stepping, renderer or GL context.

Scripted RGB observations test planning decisions, not physical color accuracy.
The real-camera integration check remains responsible for executed marks.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from color_planner import (
    BATCH_STROKES, ColorPlanner, _benefit, _regions, _scanlines, _select, palette_for,
)
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.sketch_planning.loop_planner import LoopSettings

ROOT = Path(__file__).resolve().parent / "UR3Draw"


class Observations:
    """Explicit synthetic camera inputs; deliberately no predictive ink renderer."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = frames
        self.reads = 0
        self.resets = 0
        self.plans = []
        self.colors = []
        self.goal = None
        self.surveyed = False

    def request(self, kind, value):
        if kind != "goal":
            raise AssertionError(kind)
        self.goal = value

    def reset(self):
        self.resets += 1

    def drawn(self, box, shape):
        frame = self.frames[min(self.reads, len(self.frames) - 1)]
        self.reads += 1
        self.surveyed = True
        return frame

    def set_color(self, color):
        if not self.surveyed:
            raise AssertionError("Color changed without a completed survey")
        self.colors.append(color)

    def add(self, plan):
        if not self.surveyed:
            raise AssertionError("A second batch was planned without a camera reading")
        self.surveyed = False
        self.plans.append(plan)


class ColorPlannerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pencil = replace(PencilConfig.load(ROOT / "configs/pencil.json"), tip_radius=0.0006)
        canvas = CanvasConfig.load(ROOT / "configs/canvas.json")
        cls.cell = SimpleNamespace(canvas=canvas, frame=SimpleNamespace(origin_world=np.zeros(3)),
                                   paper_centre=np.asarray(canvas.paper.centre_xy))
        cls.settings = replace(LoopSettings.default(), steps=4, max_strokes=4000,
                               spacing_min=0.00084, spacing_max=0.00084,
                               background_deg=0, turns=(0, 90, 35, -35), min_gain=0)

    def placement(self, shape, size=0.16):
        extent = size * np.asarray(shape) / max(shape)
        return GlyphPlacement(np.asarray(self.cell.canvas.canvas_map.ur3_centre_xy) - extent / 2, size)

    def run_plan(self, target, frames, **settings):
        source = Observations(frames)
        planner = ColorPlanner(replace(self.settings, **settings), self.pencil, self.cell, source)
        strokes = planner.plan(target, self.placement(target.shape[:2]))
        return strokes, source

    def test_palette_reproducible_and_retains_whole_image(self):
        rng = np.random.default_rng(12)
        image = rng.random((24, 37, 3), dtype=np.float32)
        palette = palette_for(image)
        np.testing.assert_array_equal(palette, palette_for(image))
        np.testing.assert_allclose(palette, palette_for(image[::-1, ::-1]), atol=1e-7)
        self.assertEqual(palette.shape, (16, 3))
        self.assertTrue(np.all((palette >= 0) & (palette <= 1)))
        # Rare background color must participate: no subject/center-only crop.
        two = np.zeros((20, 30, 3), dtype=np.float32)
        two[:] = (0.2, 0.3, 0.4)
        two[0, -1] = (0.95, 0.7, 0.1)
        np.testing.assert_allclose(palette_for(two), [[0.2, 0.3, 0.4], [0.95, 0.7, 0.1]], atol=1e-6)

    def test_rectangular_mapping_includes_safe_glide_tails(self):
        for shape in ((24, 61), (61, 24)):
            placement = self.placement(shape)
            extent = placement.size * np.asarray(shape) / max(shape)
            inset = self.settings.glide.extend + self.pencil.tip_radius
            for angle in (0, 90, 35, -35):
                lines = _scanlines(shape, placement, 0.002, angle, inset, 0.5)
                self.assertTrue(lines)
                points = np.concatenate([line.points for line in lines])
                local = points - placement.top_left_xy
                self.assertTrue(np.all(local >= inset - 1e-12))
                self.assertTrue(np.all(local <= extent - inset + 1e-12))
                # Physical coverage is rectangular, not stretched to a square or cropped.
                span = np.ptp(local, axis=0)
                self.assertTrue(np.all(span > extent - 2 * inset - 0.004))
                for line in lines:
                    self.assertTrue(np.all((line.rows >= 0) & (line.rows < shape[0])))
                    self.assertTrue(np.all((line.cols >= 0) & (line.cols < shape[1])))
                    direction = (line.points[-1] - line.points[0])
                    direction /= np.linalg.norm(direction)
                    tails = np.array([line.points[0] - direction * self.settings.glide.extend,
                                      line.points[-1] + direction * self.settings.glide.extend])
                    tails -= placement.top_left_xy
                    self.assertTrue(np.all(tails >= self.pencil.tip_radius - 1e-12))
                    self.assertTrue(np.all(tails <= extent - self.pencil.tip_radius + 1e-12))

    def test_residual_excludes_already_matching_regions(self):
        target = np.full((32, 48, 3), (0.2, 0.35, 0.1), dtype=np.float32)
        palette = palette_for(target)
        labels = _regions(target, palette)
        observed = np.ones_like(target)
        observed[:, :24] = target[:, :24]
        benefit = _benefit(target, observed, palette[labels])
        self.assertTrue(np.all(benefit[:, :24] <= 1e-7))
        self.assertTrue(np.all(benefit[:, 24:] > 0.01))
        lines = _scanlines(target.shape[:2], self.placement(target.shape[:2]), 0.001,
                           0, 0.002, 0.5)
        selected = _select(lines, labels, benefit, 0.001, 0.002, BATCH_STROKES)
        self.assertTrue(selected)
        for candidate in selected:
            line = lines[candidate.line]
            self.assertTrue(np.all(line.cols[candidate.start:candidate.stop] >= 24))
        self.assertEqual(_select(lines, labels, _benefit(target, target, palette[labels]),
                                 0.001, 0.002, BATCH_STROKES), [])

    def test_each_batch_responds_to_new_camera_regions(self):
        target = np.full((64, 64, 3), (0.2, 0.35, 0.1), dtype=np.float32)
        first = np.ones_like(target)
        first[:, :32] = target[:, :32]
        second = np.ones_like(target)
        second[:, 32:] = target[:, 32:]
        strokes, source = self.run_plan(target, [first, second, target], steps=1)
        self.assertEqual(len(source.plans), 2)
        midpoint = self.placement(target.shape[:2]).top_left_xy[1] + 0.08
        for stroke in source.plans[0].strokes.strokes:
            self.assertTrue(np.all(stroke.points[:, 1] >= midpoint))
        for stroke in source.plans[1].strokes.strokes:
            self.assertTrue(np.all(stroke.points[:, 1] < midpoint))
        self.assertEqual(source.reads, len(source.plans) + 1)
        self.assertTrue(all(len(plan.strokes.strokes) <= BATCH_STROKES for plan in source.plans))
        self.assertEqual(len(strokes.strokes), sum(len(plan.strokes.strokes) for plan in source.plans))
        self.assertEqual(source.resets, 1)
        np.testing.assert_array_equal(source.goal, target)
        self.assertFalse(source.goal.flags.writeable)
        self.assertTrue(target.flags.writeable)
        for plan in source.plans:
            self.assertTrue(np.isfinite(plan.targets_burger).all())
            self.assertTrue(np.any(plan.depth > 0))
            self.assertTrue(all(stroke.forces == (6.0,) for stroke in plan.strokes.strokes))

    def test_blank_and_achieved_targets_stop_without_strokes(self):
        for color in ((1, 1, 1), (0.3, 0.5, 0.2)):
            target = np.full((8, 13, 3), color, dtype=np.float32)
            strokes, source = self.run_plan(target, [target])
            self.assertEqual(strokes.strokes, ())
            self.assertEqual(source.plans, [])
            self.assertEqual(source.reads, 1)

    def test_global_budget_and_no_gain_stop(self):
        target = np.full((64, 64, 3), 0.2, dtype=np.float32)
        blank = np.ones_like(target)
        for budget in (0, 7, 70):
            strokes, source = self.run_plan(target, [blank], max_strokes=budget)
            self.assertEqual(len(strokes.strokes), budget)
            self.assertEqual(source.reads, len(source.plans) + 1)
        strokes, source = self.run_plan(target, [blank], max_strokes=1000, min_gain=0.01)
        self.assertEqual(len(source.plans), 2)
        self.assertLessEqual(len(strokes.strokes), 2 * BATCH_STROKES)

    def test_invalid_rgb_is_not_silently_rescaled(self):
        for invalid in (np.zeros((5, 5)), np.full((2, 3, 3), np.nan),
                        np.full((2, 3, 3), 255, dtype=np.uint8)):
            with self.assertRaises(ValueError):
                palette_for(invalid)


if __name__ == "__main__":
    unittest.main()

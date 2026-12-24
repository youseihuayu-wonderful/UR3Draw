#!/usr/bin/env python3
"""Focused color deposition checks; no rendering, playback or reference-image input.

Run with UR3Draw/.venv/bin/python check_color_model.py after integration joins.
These exercise upstream PencilInk.update contact trajectories, not robot dynamics;
the live camera integration check covers native stepping and camera observations.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from color_feedback_runtime import ColorGraphiteCanvas, ColorPencilInk, DEFAULT_COLOR, PIGMENT_OPACITY
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.pencil.graphite_canvas import GraphiteCanvas
from ur3_draw.runtime.drawing_rig import BRUSH, PENCIL, DrawingRig, Workcell
from ur3_draw.runtime.pencil_setup import PencilSetup

ROOT = Path(__file__).resolve().parent / "UR3Draw"


class ColorModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = replace(PencilConfig.load(ROOT / PENCIL), tip_radius=0.0006)
        cls.cell = Workcell(ROOT, BrushConfig.load(ROOT / BRUSH), cls.config, PencilSetup.plain())
        cls.scene = DrawingRig.tool_scene(cls.cell, capacity=0, tool="pencil")
        scene = cls.scene
        cls.ink = ColorPencilInk(scene.arm_scene.model, scene.paper_texture_id, scene.pencil_geom_id,
                                 scene.arm_scene.right.pen_tip_site_id, scene.slot_geom_ids,
                                 cls.cell.physical_canvas, cls.cell.frame, cls.config, cls.cell.pencil_setup)

    def setUp(self) -> None:
        self.ink.reset()

    def position(self, x: float = 0.0, y: float = 0.0, force: float = 0.0) -> np.ndarray:
        z = self.cell.physical_paper_top
        z += 0.003 if force == 0.0 else -self.config.depth_for(force)
        return np.array([*(self.cell.paper_centre + (x, y)), z])

    def stroke(self, color: tuple[float, float, float], y: float) -> None:
        self.ink.update(self.position(-0.003, y), 0.0)
        self.ink.set_color(color)
        for x in np.linspace(-0.003, 0.003, 25):
            self.ink.update(self.position(float(x), y, 6.0), 0.0)
        self.ink.update(self.position(0.003, y), 0.0)

    def test_color_preservation_lift_and_reset(self) -> None:
        red, blue = (0.8, 0.1, 0.05), (0.05, 0.15, 0.85)
        self.stroke(red, -0.003)
        rgb = self.ink.rgb_raster()
        red_pixels = rgb[..., 0] > rgb[..., 2] + 0.05
        self.assertTrue(red_pixels.any(), "Executed contact must leave red pigment")
        old_red = rgb[red_pixels].copy()
        old_texture = self.ink._texels.copy()
        old_rgb = rgb.copy()
        self.ink.set_color(blue)
        self.ink.update(self.position(-0.003, 0.003), 0.0)
        np.testing.assert_array_equal(rgb, old_rgb, err_msg="Lifted motion/color selection must not paint")
        np.testing.assert_array_equal(self.ink._texels, old_texture,
                                      err_msg="Color selection must not recolor the existing paper texture")
        for x in np.linspace(-0.003, 0.003, 25):
            self.ink.update(self.position(float(x), 0.003, 6.0), 0.0)
        with self.assertRaises(RuntimeError):
            self.ink.set_color(red)
        np.testing.assert_array_equal(rgb[red_pixels], old_red,
                                      err_msg="A disjoint blue stroke must preserve prior red pixels")
        self.assertTrue(np.any(rgb[..., 2] > rgb[..., 0] + 0.05))
        self.assertEqual(self.ink.color_switches, 2)
        self.assertFalse(rgb.flags.writeable)
        with self.assertRaises(ValueError):
            rgb[0, 0] = 0
        self.assertTrue(np.isfinite(rgb).all())
        self.assertTrue(np.all((rgb >= 0) & (rgb <= 1)))
        self.ink.reset()
        self.assertTrue(np.all(rgb == 1.0), "Reset must clear the existing evaluation view")
        np.testing.assert_array_equal(self.ink._texels, self.ink._paper_texels)
        self.assertEqual(self.ink.color_rgb, DEFAULT_COLOR)
        self.assertEqual(self.ink.color_switches, 0)
        self.assertFalse(np.any(self.ink.record().paper_tone))

    def test_overlap_allows_approximate_lightening(self) -> None:
        self.stroke((0.05, 0.05, 0.05), 0.0)
        before = self.ink.rgb_raster().copy()
        marked = np.min(before, axis=-1) < 0.9
        self.assertTrue(marked.any())
        self.stroke((0.9, 0.8, 0.5), 0.0)
        after = self.ink.rgb_raster()
        self.assertGreater(float(after[marked, 0].mean()), float(before[marked, 0].mean()))
        self.assertTrue(np.any(after[..., 0] > after[..., 2] + 0.05))
        np.testing.assert_array_equal(after[~marked & np.all(before == 1, axis=-1)], 1.0)

    def test_exact_mass_opacity_and_edge_loss(self) -> None:
        size = np.array([0.008, 0.008])
        center = np.zeros(2)
        color = ColorGraphiteCanvas(center, size, self.config.paper_px_per_m, self.config)
        graphite = GraphiteCanvas(center, size, self.config.paper_px_per_m, self.config)
        pigment = np.array([0.75, 0.15, 0.05])
        color.set_color(pigment)
        grade = self.cell.pencil_setup.held_tip(self.config).grade
        for point in (np.array([0.0, 0.0]), np.array([0.0002, 0.0]), np.array([0.0039, 0.0039]),
                      np.array([0.01, 0.01])):
            first = color.deposit(point, 6.0, 0.0001, grade, self.config.tip_radius)
            second = graphite.deposit(point, 6.0, 0.0001, grade, self.config.tip_radius)
            self.assertEqual(first, second)
        np.testing.assert_array_equal(color.tone(), graphite.tone())
        alpha = -np.expm1(-PIGMENT_OPACITY * graphite._graphite / self.config.saturation_graphite)
        expected = 1.0 + alpha[..., None] * (pigment - 1.0)
        np.testing.assert_allclose(color.rgb_raster(), expected, atol=1e-7)
        unmarked = graphite._graphite == 0
        np.testing.assert_array_equal(color.rgb_raster()[unmarked], 1.0)
        before = color.rgb_raster().copy()
        color.deposit(center, 0.0, 0.001, grade, self.config.tip_radius)
        np.testing.assert_array_equal(color.rgb_raster(), before)
        color.reset()
        color.set_color(pigment)
        color.deposit(center, 1.0, 0.0001, grade, self.config.tip_radius)
        light = color.rgb_raster().copy()
        color.reset()
        color.set_color(pigment)
        color.deposit(center, 6.0, 0.0001, grade, self.config.tip_radius)
        self.assertLess(float(color.rgb_raster().sum()), float(light.sum()),
                        "More actual contact force must deposit more pigment")


if __name__ == "__main__":
    unittest.main()

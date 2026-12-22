"""Render the saved single-glyph experiment using the unchanged UR3Draw pipeline."""

import json
import math
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_planning.glyph_episode import GlyphEpisodeFactory, GlyphJob
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.brush_planning.stroke_technique import TechniqueSettings
from ur3_draw.brush_planning.target_builder import ArmLagSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell


def main() -> None:
    root = Path(__file__).resolve().parent / "UR3Draw"
    run = root / "runs/learn/01_yong_replay"
    summary = json.loads((run / "summary.json").read_text())
    records = [json.loads(line) for line in (run / "episodes.jsonl").read_text().splitlines()]
    if len(records) != 1 or summary["failed"] != 0:
        raise ValueError("Preview requires one successful recorded glyph")
    expected = records[0]
    job = GlyphJob(**expected["job"])
    saved_motion = summary["motion"]
    motion = replace(ADOPTED_MOTION, **{
        field.name: saved_motion[field.name] for field in fields(ADOPTED_MOTION)
    })
    technique = TechniqueSettings(**saved_motion["technique_settings"])
    lag = ArmLagSettings(**saved_motion["arm_lag"])
    brush = BrushConfig.load(Path(summary["args"]["brush"]))
    cell = Workcell(root, brush)
    scene = DrawingRig.tool_scene(cell, 1, "brush")
    ink = DrawingRig.tool_ink(cell, scene, "brush")
    planner = GlyphPlanner(cell, motion, summary["planner"]["mode"], technique, None, lag)
    factory = GlyphEpisodeFactory(planner, ink, None)
    glyph = GlyphSourceSet(root / "data/glyph_sources", [job.font], None).glyph(job.font, job.char)
    result = factory.make(job, glyph)
    target = factory.measures.glyph_masks(glyph, result.placement)[0] != 0
    actual = ink.record().paper_mask != 0
    union = target | actual
    measured_iou = float(np.count_nonzero(target & actual) / np.count_nonzero(union))
    if not math.isclose(measured_iou, expected["replay_overlap"]["iou"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Preview ink differs from the original recorded IoU")
    if len(result.plan.depth) != expected["steps"] or len(result.plan.strokes) != expected["strokes"]:
        raise ValueError("Preview trajectory differs from the original experiment")

    rows, cols = np.nonzero(union)
    side = max(int(rows.max() - rows.min() + 1), int(cols.max() - cols.min() + 1)) + 44
    center_row = (int(rows.min()) + int(rows.max())) // 2
    center_col = (int(cols.min()) + int(cols.max())) // 2
    region = (slice(center_row - side // 2, center_row - side // 2 + side),
              slice(center_col - side // 2, center_col - side // 2 + side))
    target_crop = target[region]
    actual_crop = actual[region]
    panels = []
    for mask in (target_crop, actual_crop):
        rgb = np.full((*mask.shape, 3), 255, dtype=np.uint8)
        rgb[mask] = (24, 22, 20)
        panels.append(Image.fromarray(rgb).resize((280, 280), Image.Resampling.LANCZOS))
    overlay = np.full((*target_crop.shape, 3), 255, dtype=np.uint8)
    overlay[target_crop & ~actual_crop] = (183, 190, 199)
    overlay[actual_crop & target_crop] = (24, 22, 20)
    overlay[actual_crop & ~target_crop] = (187, 65, 65)
    panels.append(Image.fromarray(overlay).resize((280, 280), Image.Resampling.LANCZOS))

    font_path = root / "data/glyph_sources/noto_serif_sc/NotoSerifSC[wght].ttf"
    title_font = ImageFont.truetype(str(font_path), 28)
    label_font = ImageFont.truetype(str(font_path), 21)
    small_font = ImageFont.truetype(str(font_path), 17)
    image = Image.new("RGB", (940, 468), "white")
    draw = ImageDraw.Draw(image)
    draw.text((28, 14), f"U+{ord(job.char):04X} - CPU brush replay", fill=(24, 22, 20), font=title_font)
    draw.text((28, 57), f"{expected['strokes']} strokes   |   {expected['steps']} steps   |   IoU {measured_iou:.4f}",
              fill=(80, 85, 92), font=small_font)
    for x, label, panel in zip((28, 330, 632), ("Target glyph", "Replayed ink", "Difference overlay"), panels):
        draw.text((x + 140, 101), label, anchor="mm", fill=(24, 22, 20), font=label_font)
        image.paste(panel, (x, 122))
        draw.rectangle((x, 122, x + 280, 402), outline=(220, 223, 227), width=1)
    draw.text((28, 415), "Ideal ink only; no robot or trained model", fill=(80, 85, 92), font=small_font)
    draw.text((632, 415), "Black: match / Gray: miss / Red: extra", fill=(80, 85, 92), font=small_font)
    destination = run / "yong_comparison.png"
    image.save(destination)
    Image.fromarray(target.astype(np.uint8) * 255).save(run / "target_mask.png")
    Image.fromarray(actual.astype(np.uint8) * 255).save(run / "replay_mask.png")
    print(json.dumps({"image": str(destination), "original_record_matched": True,
                      "strokes": expected["strokes"], "steps": expected["steps"],
                      "iou": measured_iou}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

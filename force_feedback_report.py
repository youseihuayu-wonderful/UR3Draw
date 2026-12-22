#!/usr/bin/env python3
"""Render published CSV measurements without rerunning the physics experiment."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXT = "#17212b"
MUTED = "#556574"
GRID = "#dce2e7"
OFF = "#bd432d"
ON = "#2166ac"
TARGET = "#66727d"


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def load_trace(path: Path) -> dict[str, np.ndarray]:
    keys = ("time_s", "target_force_N", "measured_force_N", "actual_depth_mm",
            "planned_depth_mm", "offset_applied_mm")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {key: np.asarray([float(row[key]) for row in rows]) for key in keys}


def bounds(values: list[np.ndarray]) -> tuple[float, float, np.ndarray]:
    low = min(0.0, min(float(v.min()) for v in values))
    high = max(0.0, max(float(v.max()) for v in values))
    span = high - low
    if span == 0:
        return -0.1, 0.1, np.array([-0.1, 0.0, 0.1])
    base = 10 ** math.floor(math.log10(span / 4))
    step = next(multiplier * base for multiplier in (1, 2, 5, 10) if multiplier * base >= span / 4)
    low, high = math.floor(low / step) * step, math.ceil(high / step) * step
    return low - 0.08 * step, high + 0.08 * step, np.arange(low, high + 0.5 * step, step)


def render_report(output: Path) -> None:
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    cases = summary["cases"]
    traces = {case["id"]: load_trace(output / case["csv"]) for case in cases}
    reference = traces[cases[0]["id"]]
    pressed = reference["target_force_N"] > 0
    times = reference["time_s"][pressed]
    start, end = float(times[0]), float(times[-1])
    evaluation = summary["protocol"]["evaluation_time_s"]
    series = {}
    for case in cases:
        t = traces[case["id"]]
        series[case["id"]] = (
            t["measured_force_N"][pressed],
            (t["actual_depth_mm"] - t["planned_depth_mm"])[pressed],
            t["offset_applied_mm"][pressed],
        )
    targets = (reference["target_force_N"][pressed], np.zeros(len(times)), np.zeros(len(times)))
    limits = [bounds([v[row] for v in series.values()] + [targets[row]]) for row in range(3)]
    image = Image.new("RGB", (960, 905), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 18), "UR3 pencil: force-feedback height experiment", fill=TEXT, font=font(26))
    p = summary["protocol"]
    draw.text((24, 55), f"50 mm line | 0.5 mm target depth ({p['target_force_N']:.1f} N) | "
              f"20 Hz control | sensor seed {p['force_noise_seed']}", fill=MUTED, font=font(16))
    for x, color, label in ((24, OFF, "Feedback OFF"), (215, ON, "Feedback ON"),
                            (400, TARGET, "Target / zero reference")):
        draw.line((x, 92, x + 25, 92), fill=color, width=3)
        draw.text((x + 34, 82), label, fill=color, font=font(16))
    row_titles = ("Measured normal force (N)", "Depth error (mm; simulation truth)",
                  "Applied depth offset (mm; positive = deeper)")
    for col, offset in enumerate((0.0, 0.3)):
        left, right = 73 + col * 465, 447 + col * 465
        draw.text(((left + right) / 2, 122), f"Paper offset: +{offset:.1f} mm",
                  fill=TEXT, font=font(19), anchor="mt")
        group = [case for case in cases if case["paper_offset_mm"] == offset]
        for row in range(3):
            top, bottom = 181 + row * 221, 323 + row * 221
            low, high, ticks = limits[row]
            draw.text((left, top - 30), row_titles[row], fill=TEXT, font=font(15))

            def px(t: float) -> float:
                return left + (t - start) / (end - start) * (right - left)

            def py(value: float) -> float:
                return bottom - (value - low) / (high - low) * (bottom - top)

            draw.rectangle((px(evaluation[0]), top, px(evaluation[1]), bottom), fill="#f1f4f7")
            for value in ticks:
                y = py(float(value))
                draw.line((left, y, right, y), fill=GRID)
                draw.text((left - 8, y), f"{value:.3g}", fill=MUTED, font=font(14), anchor="rm")
            for t in np.linspace(start, end, 5):
                x = px(float(t))
                draw.line((x, top, x, bottom), fill=GRID)
                draw.text((x, bottom + 8), f"{t:.1f}", fill=MUTED, font=font(14), anchor="mt")
            draw.text(((left + right) / 2, bottom + 28), "Simulated time (s)",
                      fill=MUTED, font=font(14), anchor="mt")
            points = [(px(float(t)), py(float(y))) for t, y in zip(times, targets[row], strict=True)]
            for i in range(0, len(points), 7):
                draw.line(points[i:i + 4], fill=TARGET, width=2)
            for case in group:
                points = [(px(float(t)), py(float(y))) for t, y in
                          zip(times, series[case["id"]][row], strict=True)]
                draw.line(points, fill=ON if case["force_feedback"] else OFF, width=2)
            draw.rectangle((left, top, right, bottom), outline=GRID)
    draw.text((24, 829), "Shaded: fixed scoring window, drawing rows 21-100. Each row uses a shared scale.",
              fill=MUTED, font=font(15))
    draw.text((24, 851), "Plots show the pressed-command interval; CSV files include approach, tare and lift.",
              fill=MUTED, font=font(15))
    draw.text((24, 873), "Simulation only. Synthetic paper force is sensed but not applied to the arm dynamics.",
              fill=MUTED, font=font(15))
    image.save(output / "force_comparison.png")

    image = Image.new("RGB", (960, 495), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), "Executed pencil marks", fill=TEXT, font=font(26))
    size = summary["ink_crop"]["size_mm"]
    draw.text((24, 53), f"Same {size[0]:.2f} x {size[1]:.2f} mm crop; world +x runs left to right; no contrast enhancement.",
              fill=MUTED, font=font(15))
    for index, case in enumerate(cases):
        top = 90 + index * 92
        enabled = case["force_feedback"]
        label = f"Paper +{case['paper_offset_mm']:.1f} mm | feedback {'ON' if enabled else 'OFF'}"
        draw.text((24, top), label, fill=ON if enabled else OFF, font=font(17))
        with Image.open(output / case["ink"]) as source:
            width = 865
            height = round(source.height * width / source.width)
            if height > 51:
                height = 51
                width = round(source.width * height / source.height)
            strip = source.resize((width, height), Image.Resampling.NEAREST).convert("RGB")
        image.paste(strip, (24, top + 26))
        draw.rectangle((24, top + 26, 24 + width, top + 26 + height), outline=GRID)
    draw.text((24, 470), "Graphite from the executed simulated tip, not an ideal stroke or a robot-camera photograph.",
              fill=MUTED, font=font(15))
    image.save(output / "line_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render_report(parser.parse_args().output)

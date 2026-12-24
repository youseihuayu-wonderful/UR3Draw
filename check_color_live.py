#!/usr/bin/env python3
"""Check real RGB pigment motion, feedback, virtual switches and reset boundaries."""
from __future__ import annotations

import argparse
from dataclasses import replace
import faulthandler
import hashlib
import json
from pathlib import Path
import threading
import time

from check_camera_live import (
    Checks, calibration, check_same_views, check_views, frozen, new_threads, require,
)
import numpy as np

from camera_targets import load_drawing
from ur3_camera_runtime import UR3CameraSimulation


def test_drawing(*, white: bool = False):
    profile = load_drawing("mona-lisa-color")
    rgb = np.ones((24, 18, 3), dtype=np.float32)
    if not white:
        rgb[:8] = (0.70, 0.18, 0.12)
        rgb[8:16] = (0.16, 0.62, 0.24)
        rgb[16:] = (0.14, 0.24, 0.72)
    rgb.setflags(write=False)
    target = replace(profile.target, name="color_blocks", darkness=1.0 - rgb.mean(axis=2),
                     subject=np.ones(rgb.shape[:2], dtype=np.bool_), source=None)
    settings = replace(profile.settings, steps=2, max_strokes=240, spacing_min=0.0012)
    return replace(profile, target=target, rgb=rgb, settings=settings, size_m=0.048)


def pigment_digest(simulation: UR3CameraSimulation) -> str:
    raster = simulation._source.rig.ink.rgb_raster()
    require(not raster.flags.writeable, "Evaluation access exposes writable pigment")
    return hashlib.sha256(simulation._box.crop(raster).tobytes()).hexdigest()


def blank(simulation: UR3CameraSimulation) -> None:
    raster = simulation._source.rig.ink.rgb_raster()
    require(np.all(raster == 1.0), "Blank/reset paper retains pigment or contains the reference")


def run(root: Path) -> dict:
    baseline = set(threading.enumerate())
    profile = test_drawing()
    simulation = UR3CameraSimulation(root, profile)
    try:
        checks = Checks(simulation, 20000)
        initial = checks.ready()
        blank(simulation)
        ready_frames = check_views(simulation)
        simulation.command("start")
        checks.until(lambda s: s["strokes_started"] > 0 and s["target_force_N"] > 0,
                     "actual colored contact")
        simulation.command("pause")
        paused = checks.state()
        paused_pixels = pigment_digest(simulation)
        paused_views = check_views(simulation)
        for _ in range(4):
            stopped = checks.tick()
            require(frozen(stopped) == frozen(paused), "Paused color run advanced")
            require(stopped["color_rgb"] == paused["color_rgb"]
                    and stopped["color_switches"] == paused["color_switches"],
                    "Paused run changed its virtual pigment")
        require(pigment_digest(simulation) == paused_pixels, "Paused pigment changed")
        check_same_views(paused_views, check_views(simulation))
        simulation.command("resume")
        checks.until(lambda s: s["step"] > paused["step"], "resumed physical row")
        simulation.command("reset")
        checks.ready(np.asarray(initial["joints_rad"]))
        blank(simulation)
        require(simulation.state()["color_switches"] == 0, "Reset retained virtual color history")
        check_same_views(ready_frames, check_views(simulation))

        original_camera = calibration(simulation)
        simulation.command("start")
        source = simulation._source
        state = checks.state()
        first_error = None
        first_reading = None
        last_capture_pigment = pigment_digest(simulation)
        captures = {}
        audited = 0
        batches = set()
        while state["status"] != "complete":
            before = state
            state = checks.tick()
            if state["color_switches"] > before["color_switches"]:
                require(state["step"] == before["step"], "Virtual switch secretly advanced physics")
                require(pigment_digest(simulation) == last_capture_pigment,
                        "Virtual switch recolored old marks")
            if state["observations"] > before["observations"]:
                reading = source.latest_observation
                require(reading.shape == (*source.shape, 3) and np.isfinite(reading).all()
                        and not reading.flags.writeable, "Invalid RGB camera observation")
                snapshot = source.snapshots[-1]
                digest = hashlib.sha256(reading.tobytes()).hexdigest()
                require(digest == snapshot["observation_sha256"] == state["observation_sha256"],
                        "RGB audit does not identify the measured camera array")
                require(snapshot["time_s"] == state["simulation_time_s"], "Stale RGB timestamp")
                captures[snapshot["index"]] = digest
                last_capture_pigment = pigment_digest(simulation)
                if first_reading is None:
                    first_reading = reading.copy()
                    first_error = state["camera_error_mae"]
                    require(np.abs(reading - 1).mean() < 0.02, "Initial RGB flat field is not white")
            for entry in source.feedback_log[audited:]:
                require(entry["observation_sha256"] == captures[entry["snapshot"]],
                        "Planner used unaudited RGB pixels")
                audited += 1
            if state["phase"] == "draw" and state["batch"] not in batches:
                batches.add(state["batch"])
                require(state["planned_from_observation"] == source.snapshots[-1]["index"]
                        and state["feedback_reads"] > 0,
                        "A color batch did not use the latest camera observation")
        require(len(batches) >= 3 and state["color_switches"] >= 3, "Did not execute multiple pigments")
        reading = source.latest_observation
        require(np.abs(reading - first_reading).mean() > 0.01, "Camera never saw actual pigment")
        for index, section in enumerate((slice(1, 7), slice(9, 15), slice(17, 23))):
            channels = reading[section, 2:-2].mean(axis=(0, 1))
            require(int(np.argmax(channels)) == index,
                    f"RGB camera misplaced or lost pigment region {index}: {channels}")
        require(state["camera_error_mae"] < first_error - 0.01,
                "Executed color strokes did not improve the RGB target error")
        require(0 < state["strokes_started"] <= state["strokes_total"], "Color stroke budget exceeded")
        require(all(np.array_equal(a, b) for a, b in zip(original_camera, calibration(simulation))),
                "Color display altered the sensing camera")
        final_views = check_views(simulation)
        checks.tick()
        check_same_views(final_views, check_views(simulation))
        result = {key: state[key] for key in ("step", "simulation_time_s", "strokes_started",
                  "observations", "feedback_reads", "color_switches", "camera_error_mae")}
        result["initial_rgb_error"] = first_error
        simulation.command("reset")
        checks.ready()
        blank(simulation)
        simulation.command("start")
    finally:
        simulation.close()
    require(not new_threads(baseline), "Color planner survived pending-close cancellation")

    with_white = UR3CameraSimulation(root, test_drawing(white=True))
    try:
        checks = Checks(with_white, 100)
        with_white.command("start")
        end = checks.until(lambda s: s["status"] == "complete", "white-target completion")
        require(end["strokes_started"] == 0, "White target produced unnecessary color strokes")
        blank(with_white)
    finally:
        with_white.close()
    require(not new_threads(baseline), "White-target worker leaked")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "UR3Draw")
    args = parser.parse_args()
    faulthandler.dump_traceback_later(60, exit=True)
    start = time.monotonic()
    try:
        result = run(args.root.resolve())
    finally:
        faulthandler.cancel_dump_traceback_later()
    result["wall_seconds"] = round(time.monotonic() - start, 3)
    print("PASS: real RGB deposition; independent pigments; RGB camera feedback; pause/resume/reset; white target; cleanup")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

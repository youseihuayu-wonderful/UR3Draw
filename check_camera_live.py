#!/usr/bin/env python3
"""Fast-step the real camera-feedback runtime; no playback, mocks or wall-clock pacing."""
from __future__ import annotations

import argparse
from dataclasses import replace
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

# Match run.sh before importing NumPy or MuJoCo's native context implementation.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
if sys.platform == "darwin":
    os.environ.pop("MUJOCO_GL", None)

import numpy as np

from camera_feedback_experiment import (
    BLANK_CAMERA_MAE_LIMIT, BLANK_CAMERA_MEAN_LIMIT,
    MIN_JOINT_EXCURSION_RAD,
)
from camera_targets import CameraDrawing, load_drawing
from sketch_targets.image_file import FULL, ImageFileTarget
from ur3_camera_runtime import UR3CameraSimulation
from ur3_draw.runtime.drawing_env import CAM_HIGH
from ur3_draw.runtime.episode_runner import CONTROL_FREQ
from ur3_draw.sketch_planning.camera_source import FEEDBACK_SIZE


VIEWS = {"overview", "wrist", "ink"}
FROZEN_FIELDS = (
    "step", "simulation_time_s", "joints_rad", "batch", "observations",
    "feedback_reads", "observation_time_s", "observation_age_s",
    "observation_sha256", "planned_from_observation", "strokes_started",
    "stroke_index", "target_force_N", "measured_force_N", "force_offset_mm",
    "tip_error_mm", "max_tip_error_mm", "ik_nonconverged", "contact_steps",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def frozen(state: dict) -> dict:
    return {key: state[key] for key in FROZEN_FIELDS}


def new_threads(baseline: set[threading.Thread]) -> list[threading.Thread]:
    return [thread for thread in threading.enumerate()
            if thread not in baseline and thread.is_alive()]


def check_views(simulation: UR3CameraSimulation) -> dict[str, np.ndarray]:
    before = simulation.state()
    frames = simulation.render()
    require(set(frames) == VIEWS, "Render must supply exactly overview, wrist and ink")
    for name, image in frames.items():
        require(isinstance(image, np.ndarray) and image.dtype == np.uint8
                and image.ndim == 3 and image.shape[2] == 3
                and min(image.shape[:2]) > 1, f"Invalid RGB view: {name}")
        require(int(image.max()) > int(image.min()), f"Blank constant view: {name}")
    require(frozen(before) == frozen(simulation.state()),
            "Rendering or reading state changed physics or consumed a camera reading")
    # Renderers may reuse their output buffers; retain only these few checkpoints.
    return {name: image.copy() for name, image in frames.items()}


def check_same_views(before: dict, after: dict) -> None:
    for name in VIEWS:
        require(np.array_equal(before[name], after[name]), f"Frozen view changed: {name}")


def calibration(simulation: UR3CameraSimulation) -> tuple[np.ndarray, ...]:
    model = simulation._source.rig.scene.arm_scene.model
    camera = model.camera(CAM_HIGH).id
    return tuple(np.array(value, copy=True) for value in
                 (model.cam_pos[camera], model.cam_quat[camera], model.cam_fovy[camera]))


class Checks:
    def __init__(self, simulation: UR3CameraSimulation, max_events: int) -> None:
        self.simulation = simulation
        self.max_events = max_events
        self.events = 0
        self.max_offset_mm = 0.0
        self.pressed_measured = False

    def state(self) -> dict:
        state = self.simulation.state()
        require(state["status"] != "error" and state["error"] is None,
                f"Runtime failed: {state.get('error')}")
        require(state["mode"] == "camera", "Not the real camera-feedback adapter")
        json.dumps(state, allow_nan=False)
        joints = np.asarray(state["joints_rad"])
        require(joints.shape == (6,) and np.isfinite(joints).all(), "Invalid joint positions")
        source = self.simulation._source
        data = source.rig.env.data
        right = source.rig.scene.arm_scene.right
        require(np.array_equal(joints, data.qpos[right.qpos_adr]),
                "Published joints differ from the live MuJoCo joints")
        require(state["simulation_time_s"] == float(data.time), "Published time is not MuJoCo time")
        require(state["step"] == len(source.trace), "Published steps differ from executed control rows")
        require(state["observations"] == len(source.snapshots), "Published observation count is stale")
        require(state["feedback_reads"] == source.feedback_reads, "Published feedback audit is stale")
        require(state["ik_nonconverged"] == 0, "Inverse kinematics failed")
        require(state["contact_steps"] == 0, "Robot collided with the table or the other arm")
        for key in ("target_force_N", "measured_force_N", "force_offset_mm",
                    "tip_error_mm", "max_tip_error_mm"):
            require(np.isfinite(state[key]), f"Nonfinite physical diagnostic: {key}")
        require(state["target_force_N"] >= 0, "Negative commanded pencil force")
        require(0 <= state["tip_error_mm"] <= state["max_tip_error_mm"] + 1e-9,
                "Invalid tip tracking diagnostics")
        bound = source.settings.max_offset * 1000
        require(abs(state["force_offset_mm"]) <= bound + 1e-9, "Force correction exceeded its physical limit")
        self.max_offset_mm = max(self.max_offset_mm, abs(state["force_offset_mm"]))
        self.pressed_measured |= state["target_force_N"] > 0 and state["measured_force_N"] > 0
        if source.trace:
            row = source.trace[-1]
            require(row["ik_converged"] and row["arm_contacts"] == 0, "Unsafe actual control row")
            require(abs(row["offset_mm"]) <= bound + 1e-9
                    and abs(row["next_offset_mm"]) <= bound + 1e-9,
                    "Actual force-controller correction exceeded its limit")
        if state["status"] != "complete":
            require(state["total_steps"] is None, "Online trajectory advertises a fabricated known duration")
        return state

    def tick(self) -> dict:
        before = self.state()
        self.events += 1
        require(self.events <= self.max_events,
                f"Event budget exhausted at phase={before['phase']}, step={before['step']}")
        self.simulation.tick(wait=True)
        after = self.state()
        delta = after["step"] - before["step"]
        require(delta in (0, 1), "One tick skipped or executed multiple control rows")
        require(np.isclose(after["simulation_time_s"] - before["simulation_time_s"],
                           delta / CONTROL_FREQ, rtol=0, atol=1e-8),
                "Physics no longer advances at its original control timestep")
        captures = after["observations"] - before["observations"]
        require(captures in (0, 1), "A tick skipped or produced multiple observations")
        if captures:
            require(before["phase"] == "observe" and delta == 0,
                    "Camera capture did not occur at its separate observation boundary")
        if before["status"] in ("paused", "ready", "complete"):
            require(frozen(before) == frozen(after) and before["status"] == after["status"],
                    "Inactive tick changed the simulation")
        return after

    def until(self, predicate, description: str) -> dict:
        state = self.state()
        while not predicate(state):
            require(state["status"] == "running", f"Run stopped before {description}: {state['status']}")
            state = self.tick()
        return state

    def ready(self, initial_joints: np.ndarray | None = None) -> dict:
        state = self.state()
        require(state["status"] == "ready" and state["step"] == 0
                and state["simulation_time_s"] == 0, "Ready pose is not at zero steps and time")
        require(state["observations"] == state["feedback_reads"] == state["strokes_started"] == 0,
                "Ready run retained prior progress")
        require(state["batch"] == 0 and state["observation_sha256"] is None
                and state["observation_time_s"] is None and state["planned_from_observation"] is None,
                "Ready run retained prior observation metadata")
        source = self.simulation._source
        require(source.latest_observation is None and source.latest_image is None,
                "Ready run retained an old camera frame")
        require(source.output is None, "Live mode unexpectedly records an experiment")
        if initial_joints is not None:
            require(np.allclose(state["joints_rad"], initial_joints, rtol=0, atol=1e-12),
                    "Reset did not restore the safe survey pose")
        return state


def complete_loop(checks: Checks) -> dict:
    simulation = checks.simulation
    checks.max_offset_mm = 0.0
    checks.pressed_measured = False
    source = simulation._source
    original_calibration = calibration(simulation)
    simulation.command("start")
    state = checks.state()
    seen_phases: set[str] = set()
    hashes: dict[int, str] = {}
    first_reading = None
    audited_reads = 0
    drawn_batches: set[int] = set()
    feedback_batches: set[int] = set()
    phases_since_capture: set[str] = set()
    joints_low = joints_high = np.asarray(state["joints_rad"])
    while state["status"] != "complete":
        before = state
        state = checks.tick()
        seen_phases.add(state["phase"])
        if state["step"] > before["step"]:
            phases_since_capture.add(state["phase"])
        joints = np.asarray(state["joints_rad"])
        joints_low = np.minimum(joints_low, joints)
        joints_high = np.maximum(joints_high, joints)
        if state["observations"] > before["observations"]:
            reading, image = source.latest_observation, source.latest_image
            require(reading is not None and reading.shape == source.shape
                    and np.isfinite(reading).all() and not reading.flags.writeable,
                    "Camera grid is missing, mutable or nonfinite")
            require(image is not None and image.shape == (*FEEDBACK_SIZE, 3)
                    and image.dtype == np.uint8 and not image.flags.writeable,
                    "Latest sensor image is not an immutable real RGB frame")
            snapshot = source.snapshots[-1]
            digest = hashlib.sha256(reading.tobytes()).hexdigest()
            require(digest == snapshot["observation_sha256"] == state["observation_sha256"],
                    "Published observation digest does not match actual camera pixels")
            require(snapshot["time_s"] == state["observation_time_s"] == state["simulation_time_s"],
                    "Observation timestamp does not match the physical capture")
            hashes[snapshot["index"]] = digest
            if first_reading is None:
                require(abs(float(reading.mean())) <= BLANK_CAMERA_MEAN_LIMIT
                        and float(np.abs(reading).mean()) <= BLANK_CAMERA_MAE_LIMIT,
                        "Initial camera reading is not calibrated blank paper")
                first_reading = reading.copy()
            else:
                require({"draw", "survey", "settle"} <= phases_since_capture,
                        "Observation skipped physical drawing, survey or settling")
            phases_since_capture.clear()
        else:
            require(state["observation_sha256"] == before["observation_sha256"],
                    "Observation changed without a real camera capture")
        for read in source.feedback_log[audited_reads:]:
            require(read["read"] == audited_reads + 1 and tuple(read["shape"]) == source.shape
                    and read["snapshot"] in hashes
                    and read["observation_sha256"] == hashes[read["snapshot"]],
                    "Planner consumed an unaudited or stale camera grid")
            audited_reads += 1
        require(audited_reads == state["feedback_reads"], "Missing planner camera-read audit entries")
        if state["phase"] == "draw" and state["batch"] not in drawn_batches:
            drawn_batches.add(state["batch"])
            if state["planned_from_observation"] is not None:
                require(bool(source.feedback_log), "Batch claims feedback without consuming a camera grid")
                read = source.feedback_log[-1]
                require(state["planned_from_observation"] == read["snapshot"]
                        and read["snapshot"] == source.snapshots[-1]["index"],
                        "New drawing batch was not planned from the latest consumed camera observation")
                if read["snapshot"] > 0:
                    feedback_batches.add(state["batch"])
            elif len(drawn_batches) > 1:
                raise AssertionError("Subsequent drawing batch bypassed camera-driven replanning")
    require({"initial_settle", "transit", "draw", "survey", "settle", "observe", "observed"} <= seen_phases,
            f"Missing physical loop phases: {sorted(seen_phases)}")
    require(len(drawn_batches) > 1 and bool(feedback_batches),
            "No subsequent drawing batch executed after consuming drawn-paper feedback")
    require(first_reading is not None and source.latest_observation is not None
            and float(np.abs(source.latest_observation - first_reading).mean()) > 1e-4
            and float(source.latest_observation.mean()) > float(first_reading.mean()),
            "Actual camera feedback did not show newly deposited graphite")
    require(float(np.max(joints_high - joints_low)) > MIN_JOINT_EXCURSION_RAD,
            "Full loop did not move the actual robot joints")
    require(0 < state["strokes_started"] <= state["strokes_total"], "Execution exceeded its stroke budget")
    require(checks.max_offset_mm > 1e-6 and checks.pressed_measured,
            "Drawing did not exercise active wrist-force feedback")
    require(state["camera_error_mae"] is not None and np.isfinite(state["camera_error_mae"]),
            "Exact planner-goal comparison is missing")
    require(state["total_steps"] in (None, state["step"]), "Completed step total is incorrect")
    final_views = check_views(simulation)
    require(all(np.array_equal(a, b) for a, b in zip(original_calibration, calibration(simulation))),
            "Live display changed the calibrated feedback camera")
    checks.tick()
    check_same_views(final_views, check_views(simulation))
    return {key: state[key] for key in ("step", "simulation_time_s", "observations", "feedback_reads",
                                       "strokes_started", "camera_error_mae", "max_tip_error_mm")}


def portrait_smoke_drawing() -> CameraDrawing:
    drawing = load_drawing("mona-lisa")
    source = drawing.target.source
    width, height = source.file_size_px
    require(source.crop_box == (0, 0, width, height), "Portrait target cropped the composition")
    require(drawing.target.subject.all(), "Portrait mask removed part of the painting")
    require(abs(drawing.target.shape[1] / drawing.target.shape[0] - width / height)
            <= 1.0 / max(drawing.target.shape), "Portrait loader changed the aspect ratio")
    # The same full composition at a smaller scale keeps this control check quick.
    small = ImageFileTarget.load(Path(source.path), 64, FULL)
    target = replace(small, name=drawing.target.name, subject=np.ones(small.shape, dtype=np.bool_))
    settings = replace(drawing.settings, steps=4, dark_layers=2, max_strokes=240)
    return replace(drawing, target=target, size_m=0.064, settings=settings)


def run(root: Path, max_events: int, profile: CameraDrawing | None = None) -> dict:
    require(threading.current_thread() is threading.main_thread(), "Checks must own the main thread")
    baseline = set(threading.enumerate())
    simulation = UR3CameraSimulation(root, profile)
    try:
        checks = Checks(simulation, max_events)
        ready = checks.ready()
        initial_joints = np.asarray(ready["joints_rad"])
        initial_views = check_views(simulation)
        if profile is not None:
            box = simulation._box
            extent = box.extent(simulation._placement, profile.target.shape)
            centre = np.asarray(simulation._planning_cell.canvas.canvas_map.ur3_centre_xy)
            require(np.allclose(simulation._placement.top_left_xy + extent / 2, centre),
                    "Rectangular portrait is not centred on the paper")
            require(np.all(extent < simulation._planning_cell.canvas.paper.size_xy),
                    "Portrait extends beyond the actual paper")
            tile = initial_views["ink"][40:328, 16:304]
            gray = (tile[:, :, 0] == tile[:, :, 1]) & (tile[:, :, 1] == tile[:, :, 2])
            rows, cols = np.nonzero(gray)
            ratio = (cols.max() - cols.min() + 1) / (rows.max() - rows.min() + 1)
            require(abs(ratio - profile.target.shape[1] / profile.target.shape[0]) <= 1 / 288,
                    "Portrait preview is stretched or cropped")
        simulation.command("start")
        drawing = checks.until(lambda state: state["phase"] == "draw" and state["target_force_N"] > 0,
                               "active drawing")
        require(np.max(np.abs(np.asarray(drawing["joints_rad"]) - initial_joints))
                > MIN_JOINT_EXCURSION_RAD, "Start advanced counters without real joint movement")
        moving_views = check_views(simulation)
        for name in ("overview", "wrist"):
            require(not np.array_equal(initial_views[name], moving_views[name]),
                    f"Robot moved but its live {name} camera did not change")
        simulation.command("pause")
        paused = checks.state()
        require(paused["status"] == "paused" and frozen(paused) == frozen(drawing),
                "Pause changed the executed row")
        paused_views = check_views(simulation)
        for _ in range(4):
            require(frozen(checks.tick()) == frozen(paused), "Paused tick changed physical or camera state")
        check_same_views(paused_views, check_views(simulation))
        simulation.command("resume")
        resumed = checks.state()
        require(resumed["status"] == "running" and frozen(resumed) == frozen(paused),
                "Resume reset the run or skipped a control row")
        continued = checks.until(lambda state: state["step"] > paused["step"], "resumed control row")
        require(continued["step"] == paused["step"] + 1
                and not np.array_equal(continued["joints_rad"], paused["joints_rad"]),
                "Resume did not continue real movement from the paused row")
        require(bool(new_threads(baseline)), "No planner worker is waiting on the unfinished drawing request")
        old_source = simulation._source
        simulation.command("reset")
        checks.ready(initial_joints)
        require(simulation._source is not old_source, "Reset reused a single-episode source")
        require(not new_threads(baseline), "Reset left the cancelled planner worker alive")
        reset_views = check_views(simulation)
        check_same_views(initial_views, reset_views)
        for _ in range(3):
            checks.tick()
        checks.ready(initial_joints)
        check_same_views(reset_views, check_views(simulation))
        result = complete_loop(checks)
        # Start after completion creates a fresh worker. Its reset handshake stays
        # pending while the main thread executes initial settling, before capture.
        simulation.command("start")
        pending = checks.until(lambda state: state["phase"] == "initial_settle", "pending reset handshake")
        require(pending["observations"] == 0 and bool(new_threads(baseline)),
                "Cancellation case did not reach a pending planner request")
        started = time.monotonic()
        simulation.close()
        require(time.monotonic() - started < 10, "Cancelling a pending planner request took too long")
        require(not new_threads(baseline), "Close left a new Python worker thread alive")
        simulation.close()
        result["events"] = checks.events
        return result
    finally:
        simulation.close()


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Must be positive")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "UR3Draw")
    parser.add_argument("--portrait-smoke", action="store_true",
                        help="Check the full Mona Lisa composition at 64 px / 64 mm with a smaller stroke budget")
    parser.add_argument("--max-events", type=positive_int, default=20000,
                        help="Finite tick budget across all cases (default: 20000)")
    parser.add_argument("--timeout", type=positive_int, default=90,
                        help="Hard wall-time guard in seconds, not simulation pacing (default: 90)")
    args = parser.parse_args()
    started = time.monotonic()
    # Also bounds a deadlocked tick/close; the native watchdog prints all stacks
    # and exits nonzero without requiring another Python thread to acquire the GIL.
    faulthandler.dump_traceback_later(args.timeout, exit=True)
    try:
        drawing = portrait_smoke_drawing() if args.portrait_smoke else None
        result = run(args.root.resolve(), args.max_events, drawing)
    finally:
        faulthandler.cancel_dump_traceback_later()
    result["wall_seconds"] = round(time.monotonic() - started, 3)
    print("PASS: real motion and views; pause/resume; pending reset; camera replanning; "
          "force/IK/contact bounds; cancellation cleanup")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

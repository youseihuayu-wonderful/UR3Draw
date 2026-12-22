#!/usr/bin/env python3
"""Reproduce pencil force feedback with an unobserved paper-height disturbance.

Uses upstream robot dynamics, IK, pencil deposition, wrist sensing and ForceLoop.
No camera, ideal-tip replay, learned policy or hardware is used. Ground truth is
logged only after the controller update; it never changes the nominal plan.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
if sys.platform == "darwin":
    os.environ.pop("MUJOCO_GL", None)

import mujoco
import numpy as np
from PIL import Image

from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.drawing_rig import BRUSH, FORCE_SEED, PENCIL, SUBSTEPS, DrawingRig, Workcell
from ur3_draw.runtime.episode_runner import CONTROL_FREQ
from ur3_draw.runtime.force_loop import ForceLoop, ForceLoopSettings
from ur3_draw.scene.sheet_spec import PAPER_GEOM

from force_feedback_report import render_report

ROOT = Path(__file__).resolve().parent
DRAW_ROWS = 100
EVALUATION_SKIP = 20
SETTINGS = ForceLoopSettings()


@dataclass(frozen=True)
class Plan:
    phase: np.ndarray
    targets: np.ndarray
    depth: np.ndarray
    force: np.ndarray
    paper_top: float
    paper_centre: np.ndarray
    paper_size: np.ndarray
    yaw: float


def make_plan(cell: Workcell, pencil: PencilConfig) -> Plan:
    """Build once from nominal geometry, not once per disturbed workcell."""
    x0, x1 = cell.paper_centre[0] - 0.025, cell.paper_centre[0] + 0.025
    y = float(cell.paper_centre[1])
    phases, positions = [], []

    def segment(name: str, count: int, xa: float, xb: float, ha: float, hb: float) -> None:
        for x, height in zip(np.linspace(xa, xb, count + 1)[1:],
                             np.linspace(ha, hb, count + 1)[1:], strict=True):
            phases.append(name)
            positions.append((x, y, cell.paper_top + height))

    segment("hover_start", 20, x0, x0, 0.010, 0.010)
    segment("approach", 20, x0, x0, 0.010, 0.0)
    segment("press", 10, x0, x0, 0.0, -0.0005)
    segment("settle", 40, x0, x0, -0.0005, -0.0005)
    segment("draw", DRAW_ROWS, x0, x1, -0.0005, -0.0005)
    segment("hold_end", 10, x1, x1, -0.0005, -0.0005)
    segment("lift", 21, x1, x1, -0.0005, 0.010)
    segment("hover_end", 20, x1, x1, 0.010, 0.010)
    targets = np.asarray(positions)
    depth = np.maximum(cell.paper_top - targets[:, 2], 0.0)
    force = np.asarray([pencil.force(float(d)) for d in depth])
    for array in (targets, depth, force):
        array.setflags(write=False)
    return Plan(np.asarray(phases), targets, depth, force, cell.paper_top,
                cell.paper_centre, np.asarray(cell.canvas.paper.size_xy), cell.canvas.pen_yaw)


def run_case(root: Path, brush: BrushConfig, pencil: PencilConfig, plan: Plan,
             paper_offset: float, feedback: bool) -> tuple[dict, list[dict], np.ndarray]:
    name = f"{'raised' if paper_offset else 'nominal'}_{'closed' if feedback else 'open'}"
    cell = Workcell(root, brush, pencil, paper_offset=paper_offset)
    scene = DrawingRig.tool_scene(cell, capacity=0, tool="pencil")
    # An empty camera set avoids all OpenGL contexts and episode image buffers.
    renderer = CameraRenderer(scene.arm_scene.model, {})
    rig = DrawingRig(cell, scene, renderer, DrawingRig.tool_ink(cell, scene, "pencil"), command_delay=0)
    rows = []
    try:
        right = scene.arm_scene.right
        quaternion = PenIK.pen_down_quat(plan.yaw)
        first = rig.ik.solve_from_seeds(plan.targets[0], quaternion)
        if not first.converged:
            raise RuntimeError(f"{name}: initial hover IK did not converge")
        rig.env.reset(first.q)
        geom = scene.arm_scene.model.geom(PAPER_GEOM).id
        geometry_top = float(rig.env.data.geom_xpos[geom, 2] + scene.arm_scene.model.geom_size[geom, 2])
        np.testing.assert_allclose(geometry_top, cell.physical_paper_top, rtol=0, atol=1e-10)

        # Only the NOMINAL paper height is available to this controller.
        loop = ForceLoop(SETTINGS, pencil.holder_stiffness, rig.env.force_sensor,
                         right.pen_tip_site_id, plan.paper_top)
        loop.reset()
        warm = first.q
        commanded = np.empty(3)
        for i, nominal in enumerate(plan.targets):
            planned_force = float(plan.force[i])
            height = float(nominal[2] - plan.paper_top)
            commanded[:] = nominal
            if feedback:
                commanded[2] = loop.commanded_z(float(nominal[2]), planned_force, height)
            result = rig.ik.solve(commanded, quaternion, warm)
            warm = result.q
            rig.env.step(result.q)
            measured = loop.measured(rig.env.data)
            # Both conditions use the same upstream air-tare rule. In the open
            # condition, pressed rows never update the depth-offset controller.
            if feedback or planned_force == 0.0:
                loop.after_step(rig.env.data, planned_force, height)

            # Evaluation only: neither this tip nor the true paper height enters
            # ForceLoop. The contact force is the upstream pencil spring model.
            tip = rig.ink.physical_tip(rig.env.data.site_xpos[right.pen_tip_site_id])
            depth = max(0.0, cell.physical_paper_top - float(tip[2]))
            row = dict(step=i, time_s=float(rig.env.data.time), phase=str(plan.phase[i]),
                       assumed_paper_z_m=plan.paper_top, physical_paper_z_m=geometry_top,
                       planned_x_m=float(nominal[0]), planned_y_m=float(nominal[1]),
                       planned_z_m=float(nominal[2]), commanded_z_m=float(commanded[2]),
                       actual_x_m=float(tip[0]), actual_y_m=float(tip[1]), actual_z_m=float(tip[2]),
                       planned_depth_mm=float(plan.depth[i] * 1000), actual_depth_mm=depth * 1000,
                       target_force_N=planned_force, measured_force_N=measured,
                       contact_force_N=float(pencil.force(depth)),
                       offset_applied_mm=float((nominal[2] - commanded[2]) * 1000),
                       offset_next_mm=loop.offset * 1000, ik_converged=int(result.converged),
                       arm_contacts=int(rig.env.arm_contacts()))
            row.update({f"q{j}_rad": float(q) for j, q in enumerate(rig.env.data.qpos[right.qpos_adr])})
            rows.append(row)
        record = rig.ink.record()
        np.testing.assert_allclose(record.press_depth * 1000, column(rows, "actual_depth_mm"),
                                   rtol=0, atol=1e-9)
        result = dict(id=name, paper_offset_mm=paper_offset * 1000, force_feedback=feedback,
                      csv=f"{name}.csv", ink=f"{name}.png", metrics=measure(rows),
                      ink_pixels=int(np.count_nonzero(record.paper_tone)))
        return result, rows, record.paper_tone
    finally:
        rig.close()


def column(rows: list[dict], name: str) -> np.ndarray:
    return np.asarray([row[name] for row in rows], dtype=float)


def evaluation_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["phase"] == "draw"][EVALUATION_SKIP:]


def measure(rows: list[dict]) -> dict:
    evaluated = evaluation_rows(rows)
    force_error = column(evaluated, "measured_force_N") - column(evaluated, "target_force_N")
    truth_error = column(evaluated, "contact_force_N") - column(evaluated, "target_force_N")
    depth_error = column(evaluated, "actual_depth_mm") - column(evaluated, "planned_depth_mm")
    pressed = [row for row in rows if row["target_force_N"] > 0]
    return dict(evaluation_rows=len(evaluated), measured_force_mae_N=float(np.abs(force_error).mean()),
                contact_force_mae_N=float(np.abs(truth_error).mean()),
                depth_mae_mm=float(np.abs(depth_error).mean()),
                depth_error_p95_mm=float(np.percentile(np.abs(depth_error), 95)),
                mean_offset_mm=float(column(evaluated, "offset_applied_mm").mean()),
                peak_contact_force_N=float(column(rows, "contact_force_N").max()),
                offset_limit_pressed_rows=int(np.count_nonzero(
                    np.abs(column(pressed, "offset_next_mm")) >= SETTINGS.max_offset * 1000 - 1e-9)),
                ik_nonconverged=int(np.count_nonzero(column(rows, "ik_converged") == 0)),
                arm_contact_steps=int(np.count_nonzero(column(rows, "arm_contacts"))),
                simulated_seconds=float(rows[-1]["time_s"]))


def validate(cases: list[dict], traces: list[list[dict]], plan: Plan, pencil: PencilConfig) -> list[str]:
    """Protocol checks, not a claim that feedback must improve every experiment."""
    expected = {(0.0, False), (0.0, True), (0.3, False), (0.3, True)}
    if {(c["paper_offset_mm"], c["force_feedback"]) for c in cases} != expected or len(cases) != 4:
        raise AssertionError("The four independent experimental conditions are required")
    for case, rows in zip(cases, traces, strict=True):
        values = np.asarray([[v for k, v in row.items() if k != "phase"] for row in rows])
        if not np.isfinite(values).all() or len(rows) != len(plan.targets):
            raise AssertionError(f"{case['id']}: incomplete or non-finite trace")
        np.testing.assert_allclose(column(rows, "time_s"), np.arange(1, len(rows) + 1) / CONTROL_FREQ,
                                   rtol=0, atol=1e-9)
        for axis, name in enumerate(("planned_x_m", "planned_y_m", "planned_z_m")):
            np.testing.assert_array_equal(column(rows, name), plan.targets[:, axis])
        np.testing.assert_array_equal(column(rows, "target_force_N"), plan.force)
        np.testing.assert_array_equal(column(rows, "assumed_paper_z_m"), np.full(len(rows), plan.paper_top))
        np.testing.assert_allclose(column(rows, "physical_paper_z_m") - plan.paper_top,
                                   case["paper_offset_mm"] / 1000, rtol=0, atol=1e-10)
        actual_depth = 1000 * np.maximum(column(rows, "physical_paper_z_m") - column(rows, "actual_z_m"), 0)
        np.testing.assert_allclose(column(rows, "actual_depth_mm"), actual_depth, rtol=0, atol=1e-9)
        forces = np.asarray([pencil.force(float(d / 1000)) for d in actual_depth])
        np.testing.assert_allclose(column(rows, "contact_force_N"), forces, rtol=0, atol=1e-9)
        previous = np.r_[0.0, column(rows, "offset_next_mm")[:-1]]
        force = column(rows, "target_force_N")
        height = column(rows, "planned_z_m") - plan.paper_top
        expected_applied = np.where((force > 0) | (height < SETTINGS.tare_height), previous, 0)
        expected_next = previous.copy()
        if case["force_feedback"]:
            pressed = force > 0
            expected_next[pressed] = np.clip(previous[pressed] + 1000 * SETTINGS.gain *
                (force[pressed] - column(rows, "measured_force_N")[pressed]) / pencil.holder_stiffness,
                -1000 * SETTINGS.max_offset, 1000 * SETTINGS.max_offset)
        else:
            expected_applied[:] = 0
            expected_next[:] = 0
        np.testing.assert_allclose(column(rows, "offset_applied_mm"), expected_applied, rtol=0, atol=1e-9)
        np.testing.assert_allclose(column(rows, "offset_next_mm"), expected_next, rtol=0, atol=1e-9)
        np.testing.assert_allclose(column(rows, "commanded_z_m"),
                                   plan.targets[:, 2] - expected_applied / 1000, rtol=0, atol=1e-12)
        final_hover = [r for r in rows if r["phase"] == "hover_end"]
        np.testing.assert_array_equal(column(final_hover, "contact_force_N"), np.zeros(len(final_hover)))
        joints = np.column_stack([column(rows, f"q{j}_rad") for j in range(6)])
        if not np.any(np.ptp(joints, axis=0) > 0.001):
            raise AssertionError(f"{case['id']}: no executed robot joint motion")
        metrics = case["metrics"]
        if metrics["ik_nonconverged"] or metrics["arm_contact_steps"] or case["ink_pixels"] == 0:
            raise AssertionError(f"{case['id']}: invalid execution; inspect its CSV")
        if metrics["evaluation_rows"] != DRAW_ROWS - EVALUATION_SKIP:
            raise AssertionError("The evaluation window must be fixed before inspecting outcomes")
    return ["all_four_conditions", "identical_nominal_plan", "actual_paper_geometry",
            "finite_20_hz_execution", "upstream_ink_depth_agreement", "bounded_feedback_update",
            "zero_compensation_when_disabled", "clear_final_hover", "actual_joint_motion",
            "no_ik_failures_or_arm_contacts", "nonempty_executed_ink", "fixed_evaluation_window"]


def save_ink(output: Path, cases: list[dict], traces: list[list[dict]],
             tones: list[np.ndarray], plan: Plan) -> dict:
    # One common crop includes every executed contact position and the target.
    points = np.asarray([(r["actual_x_m"], r["actual_y_m"]) for rows in traces for r in rows
                         if r["contact_force_N"] > 0] + [tuple(p) for p in plan.targets[:, :2]])
    lower, upper = points.min(axis=0) - (0.005, 0.002), points.max(axis=0) + (0.005, 0.002)
    origin = plan.paper_centre - plan.paper_size / 2
    scale = np.asarray(tones[0].shape) / plan.paper_size
    lo = np.maximum(0, np.floor((lower - origin) * scale).astype(int))
    hi = np.minimum(tones[0].shape, np.ceil((upper - origin) * scale).astype(int))
    for case, tone in zip(cases, tones, strict=True):
        crop = tone[lo[0]:hi[0], lo[1]:hi[1]]
        if np.count_nonzero(crop) != case["ink_pixels"]:
            raise AssertionError("The shared crop must retain all deposited graphite")
        # Transpose raster axes: image horizontal is world +x, vertical is world +y.
        Image.fromarray(255 - crop.T).save(output / case["ink"])
    return dict(world_xy_lower_m=(origin + lo / scale).tolist(),
                world_xy_upper_m=(origin + hi / scale).tolist(),
                size_mm=((hi - lo) / scale * 1000).tolist(),
                contrast="unmodified: white = blank paper; black = darkness 1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / f"force_feedback_{stamp}",
                        help="New output directory; existing results are never overwritten")
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists: {output}. Choose a new --output directory.")
    root = ROOT / "UR3Draw"
    brush, pencil = BrushConfig.load(root / BRUSH), PencilConfig.load(root / PENCIL)
    plan = make_plan(Workcell(root, brush, pencil), pencil)
    cases, traces, tones = [], [], []
    for offset in (0.0, 0.0003):
        for feedback in (False, True):
            case, rows, tone = run_case(root, brush, pencil, plan, offset, feedback)
            with (output / case["csv"]).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            cases.append(case)
            traces.append(rows)
            tones.append(tone)
            m = case["metrics"]
            print(f"{case['id']}: depth MAE {m['depth_mae_mm']:.4f} mm; "
                  f"measured-force MAE {m['measured_force_mae_N']:.4f} N", flush=True)
    checks = validate(cases, traces, plan, pencil)
    crop = save_ink(output, cases, traces, tones, plan)
    evaluated = evaluation_rows(traces[0])
    summary = dict(schema_version=1, experiment="UR3 pencil force feedback with hidden paper-height offset",
        environment=dict(python=platform.python_version(), mujoco=mujoco.__version__, numpy=np.__version__,
                         upstream_commit=subprocess.check_output(
                             ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()),
        protocol=dict(control_hz=CONTROL_FREQ, physics_substeps=SUBSTEPS, rows_per_case=len(plan.targets),
                      line_length_mm=50, nominal_depth_mm=0.5, drawing_speed_mm_s=10,
                      target_force_N=float(plan.force.max()), force_noise_seed=FORCE_SEED,
                      holder_stiffness_N_per_m=pencil.holder_stiffness,
                      force_loop=asdict(SETTINGS), pencil_wear=False, pencil_length_known=True,
                      evaluation="Drawing rows 21-100 (one-based), fixed before running",
                      evaluation_time_s=[evaluated[0]["time_s"], evaluated[-1]["time_s"]],
                      plan_sha256=hashlib.sha256(plan.targets.tobytes() + plan.force.tobytes()).hexdigest()),
        limitations=["Simulation only; no physical robot validation.",
                     "Paper forces feed the synthetic wrist sensor, not the arm dynamics.",
                     "A pencil-holder depth controller, not brush or bristle force control.",
                     "One fixed noise seed and one line; no statistical robustness claim.",
                     "No camera feedback or learned policy in this experiment."],
        validation=dict(passed=True, checks=checks), ink_crop=crop, cases=cases,
        closed_loop_offset_shift_mm=cases[3]["metrics"]["mean_offset_mm"] - cases[1]["metrics"]["mean_offset_mm"])
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    render_report(output)
    print(f"PASS: {len(checks)} protocol checks across all four conditions.\nResults: {output}")


if __name__ == "__main__":
    main()

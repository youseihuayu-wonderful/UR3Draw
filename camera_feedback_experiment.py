#!/usr/bin/env python3
"""Compare model-planned execution with camera-fed LoopPlanner pencil execution.

Both conditions use real simulated joint dynamics and wrist-force feedback. Only
camera_feedback feeds observed paper back into planning. A hidden 0.6 graphite
transfer multiplier changes deposition, not pencil geometry or mechanical wear.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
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
from scipy.ndimage import gaussian_filter

from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.pencil.pencil_tip import TipState
from ur3_draw.runtime.drawing_rig import BRUSH, FORCE_SEED, PENCIL, SUBSTEPS, Workcell
from ur3_draw.runtime.episode_runner import CONTROL_FREQ
from ur3_draw.runtime.force_loop import ForceLoopSettings
from ur3_draw.runtime.pencil_setup import PencilSetup
from ur3_draw.sketch_planning.camera_source import FEEDBACK_SIZE, SETTLE_ROWS, SURVEY_HEIGHT, SURVEY_XY
from ur3_draw.sketch_planning.drawing_source import DrawingSource, ReplaySource
from ur3_draw.sketch_planning.glide_target_builder import GlideTargetBuilder
from ur3_draw.sketch_planning.loop_planner import LoopPlanner, LoopSettings
from ur3_draw.sketch_planning.sketch_episode import SketchBox
from ur3_draw.sketch_planning.sketch_planner import HATCH, SketchStrokes
from ur3_draw.sketch_planning.sketch_target_builder import SketchPlan
from ur3_draw.sketch_planning.tone_goal import ToneGoal, ToneGoalSettings

from camera_feedback_runtime import CameraFeedbackSource
from camera_feedback_report import render_report

ROOT = Path(__file__).resolve().parent
DEPOSITION_GAIN = 0.6
GRID_SHAPE = (64, 64)
BOX_SIZE_M = 0.032
BLUR_SIGMA_MM = 1.0
BLANK_CAMERA_MEAN_LIMIT = 0.03
BLANK_CAMERA_MAE_LIMIT = 0.05
MIN_JOINT_EXCURSION_RAD = 0.01
MIN_FINAL_INK_MEAN = 0.0001
FORCE_SETTINGS = ForceLoopSettings()


@dataclass(frozen=True)
class ProceduralSource:
    kind: str = "procedural_shaded_geometry"
    revision: int = 1


def make_target() -> TargetImage:
    """A deterministic shaded rectangle with a soft circular feature, no downloads."""
    y, x = np.meshgrid((np.arange(GRID_SHAPE[0]) + 0.5) / GRID_SHAPE[0],
                       (np.arange(GRID_SHAPE[1]) + 0.5) / GRID_SHAPE[1], indexing="ij")
    subject = (x >= 0.14) & (x <= 0.86) & (y >= 0.16) & (y <= 0.84)
    disk = np.clip(1.0 - np.hypot(x - 0.60, y - 0.43) / 0.18, 0.0, 1.0)
    darkness = np.where(subject, 0.18 + 0.48 * (x - 0.14) / 0.72 + 0.20 * disk
                        + 0.08 * (y - 0.16) / 0.68, 0.0).astype(np.float32)
    return TargetImage("shaded_rectangle_and_disk", darkness, ProceduralSource(), subject)


def planner_settings() -> LoopSettings:
    defaults = LoopSettings.default()
    # The score is the subject goal. Exclude backdrop components smaller than the
    # full image, so this small subject gets no unscored decorative backdrop.
    return replace(defaults, steps=8, max_strokes=120,
                   backdrop=replace(defaults.backdrop, min_part=1.0))


class RecordedGoal(ToneGoal):
    """Retain exactly the array returned to LoopPlanner, not a second approximation."""

    def __init__(self, settings: ToneGoalSettings) -> None:
        super().__init__(settings)
        self.value: np.ndarray | None = None
        self.top: float | None = None

    def goal(self, target: TargetImage, px_per_m: float, top: float) -> np.ndarray:
        value = super().goal(target, px_per_m, top)
        self.value = value
        self.top = float(top)
        return value


def canonical_strokes(plan: SketchPlan, contour_force: float) -> list[dict]:
    """Only drawing decisions: ordered painter-frame vertices and segment forces."""
    return [dict(kind=stroke.kind, layer=int(stroke.layer), grade=stroke.grade,
                 points_m=np.asarray(stroke.points, dtype=np.float64).tolist(),
                 forces_N=list(stroke.forces) if stroke.forces is not None else
                 [float(contour_force)] * (len(stroke.points) - 1))
            for stroke in plan.strokes.strokes]


def digest(record: object) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RecordedSource:
    """Observe upstream group boundaries without changing any planning reading."""

    def __init__(self, source: DrawingSource, contour_force: float, retain_plans: bool) -> None:
        self.source = source
        self.contour_force = contour_force
        self.retain_plans = retain_plans
        self.plans: list[SketchPlan] = []
        self.groups: list[dict] = []
        self.reads = 0

    def reset(self) -> None:
        self.plans.clear()
        self.groups.clear()
        self.reads = 0
        self.source.reset()

    def add(self, plan: SketchPlan) -> None:
        strokes = canonical_strokes(plan, self.contour_force)
        group = dict(index=len(self.groups), planning_reads_before=self.reads,
                     strokes=strokes, decision_sha256=digest(strokes))
        if isinstance(self.source, CameraFeedbackSource):
            observation = self.source.snapshots[-1]
            group.update(camera_snapshot_before=observation["index"],
                         camera_observation_sha256=observation["observation_sha256"],
                         camera_feedback_reads_before=self.source.feedback_reads)
        self.source.add(plan)
        if self.retain_plans:
            self.plans.append(plan)
        self.groups.append(group)

    def drawn(self, box: SketchBox, shape: tuple[int, int]) -> np.ndarray:
        values = self.source.drawn(box, shape)
        self.reads += 1
        return values

    def held(self) -> TipState:
        return self.source.held()

    def tray(self) -> tuple[TipState | None, ...]:
        return self.source.tray()


def plan_with_goal(settings: LoopSettings, cell: Workcell, pencil: PencilConfig,
                   source: RecordedSource, target: TargetImage,
                   placement: GlyphPlacement) -> tuple[SketchStrokes, np.ndarray, float]:
    planner = LoopPlanner(settings, pencil, cell, source)
    recorded = RecordedGoal(settings.goal)
    planner.tone_goal = recorded
    strokes = planner.plan(target, placement)
    if recorded.value is None or recorded.top is None:
        raise RuntimeError("LoopPlanner did not construct its tone goal")
    return strokes, recorded.value, recorded.top


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_darkness(path: Path, darkness: np.ndarray) -> None:
    Image.fromarray(np.rint(255.0 * (1.0 - np.clip(darkness, 0.0, 1.0))).astype(np.uint8)).save(path)


def score_snapshots(directory: Path, snapshots: list[dict], goal: np.ndarray) -> None:
    """Score disk artifacts, never call drawn() or inspect ink during planning."""
    sigma_px = BLUR_SIGMA_MM * 0.001 * max(goal.shape) / BOX_SIZE_M
    blurred_goal = gaussian_filter(goal, sigma_px, mode="reflect", truncate=4.0)
    for snapshot in snapshots:
        for source, prefix in (("ink", "ink"), ("observation", "camera")):
            values = np.load(directory / snapshot[source], allow_pickle=False)
            if values.shape != goal.shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid {source} grid in {directory.name}, snapshot {snapshot['index']}")
            snapshot[f"{prefix}_mae"] = float(np.abs(values - goal).mean())
            snapshot[f"{prefix}_blurred_mae"] = float(np.abs(
                gaussian_filter(values, sigma_px, mode="reflect", truncate=4.0) - blurred_goal).mean())


def invalid_image_checks(source: CameraFeedbackSource) -> dict[str, bool]:
    """Malformed images exercise conversion only, never stand in for an observation."""
    checks = {}
    for name, shape in (("missing_paper_rejected", (*FEEDBACK_SIZE, 3)),
                        ("wrong_sized_rgb_rejected", (32, 32, 3))):
        try:
            source.observe_rgb(np.zeros(shape, dtype=np.uint8))
        except ValueError:
            checks[name] = True
        else:
            checks[name] = False
    return checks


def run_case(output: Path, case_id: str, settings: LoopSettings, planning_cell: Workcell,
             physical_cell: Workcell, pencil: PencilConfig, builder: GlideTargetBuilder,
             box: SketchBox, target: TargetImage, placement: GlyphPlacement,
             preplanned: RecordedSource | None, goal: np.ndarray) -> tuple[dict, list[dict], dict, list[dict]]:
    directory = output / case_id
    source = CameraFeedbackSource(planning_cell, physical_cell, builder, box, target.shape, directory)
    try:
        checks = invalid_image_checks(source)
        nominal_tip = planning_cell.pencil_setup.held_tip(pencil).state()
        if preplanned is not None:
            source.reset()
            groups = preplanned.groups
            for group, plan in zip(groups, preplanned.plans, strict=True):
                group.update(camera_snapshot_before=source.snapshots[-1]["index"],
                             camera_feedback_reads_before=source.feedback_reads)
                source.add(plan)
            planning_reads = preplanned.reads
        else:
            recorded = RecordedSource(source, settings.contour_force, retain_plans=False)
            _, camera_goal, _ = plan_with_goal(settings, planning_cell, pencil, recorded, target, placement)
            groups = recorded.groups
            planning_reads = recorded.reads
            checks["exact_planner_goal_matches"] = np.array_equal(camera_goal, goal)
        checks["nominal_held_tip_and_empty_tray"] = source.held() == nominal_tip and source.tray() == ()
        trace_file = source.save_trace()
        score_snapshots(directory, source.snapshots, goal)
        last = source.snapshots[-1]
        metrics = {f"final_{name}": last[name] for name in
                   ("ink_mae", "ink_blurred_mae", "camera_mae", "camera_blurred_mae")}
        execution = source.stats()
        execution["planner_read_calls"] = planning_reads
        stroke_record = dict(schema_version=1, coordinate_frame="UR3 painter xy, metres",
                             force_units="N", excludes="Survey, settling and transit rows",
                             planning_source="nominal ReplaySource" if preplanned is not None else
                                             "signed calibrated camera observation",
                             groups=groups, decision_sha256=digest([g["strokes"] for g in groups]))
        write_json(directory / "strokes.json", stroke_record)
        case = dict(id=case_id, label="Model-planned execution" if preplanned is not None else "Camera feedback",
                    directory=case_id, trace=trace_file, strokes_file="strokes.json",
                    snapshots=source.snapshots, metrics=metrics, execution=execution,
                    camera=source.metadata())
        return case, source.trace, checks, groups
    finally:
        source.close()


def changed_decisions(baseline: list[dict], feedback: list[dict]) -> dict:
    """Compare shared hatch-layer ordinals; a longer plan alone cannot pass."""
    def by_layer(groups: list[dict]) -> dict[int, list[tuple[dict, dict]]]:
        layers: dict[int, list[tuple[dict, dict]]] = {}
        for group in groups:
            for stroke in group["strokes"]:
                if stroke["kind"] == HATCH:
                    layers.setdefault(stroke["layer"], []).append((stroke, group))
        return layers

    left, right = by_layer(baseline), by_layer(feedback)
    compared = changed = 0
    first = None
    for layer in sorted(left.keys() & right.keys()):
        for ordinal, ((a, _), (b, group)) in enumerate(zip(left[layer], right[layer])):
            if group["camera_feedback_reads_before"] <= 0 or group["camera_snapshot_before"] <= 0:
                continue
            compared += 1
            if a["points_m"] != b["points_m"] or a["forces_N"] != b["forces_N"]:
                changed += 1
                if first is None:
                    first = dict(layer=layer, ordinal=ordinal, camera_group=group["index"],
                                 camera_snapshot=group["camera_snapshot_before"],
                                 observation_sha256=group["camera_observation_sha256"],
                                 model_stroke=a, camera_stroke=b)
    return dict(shared_post_observation_strokes_compared=compared,
                changed_coordinates_or_forces=changed, first_changed_decision=first,
                criterion="Different coordinates or forces at a shared hatch-layer ordinal after a drawn-paper reading")


def validate(output: Path, cases: list[dict], traces: list[list[dict]],
             local_checks: list[dict], groups: list[list[dict]], settings: LoopSettings,
             decision: dict) -> dict:
    passed, failed = [], []

    def check(name: str, condition: bool) -> None:
        (passed if condition else failed).append(name)

    check("identical_camera_calibration_sensor_seeds_and_force_settings", cases[0]["camera"] == cases[1]["camera"])
    check("runtime_uses_predeclared_force_settings", all(
        case["camera"]["force_loop"] == asdict(FORCE_SETTINGS) for case in cases))
    for case, rows, checks, batches in zip(cases, traces, local_checks, groups, strict=True):
        prefix = case["id"] + ":"
        for name, result in checks.items():
            check(prefix + name, result)
        directory = output / case["directory"]
        snapshots, stats = case["snapshots"], case["execution"]
        blank_ink = np.load(directory / snapshots[0]["ink"], allow_pickle=False)
        blank_camera = np.load(directory / snapshots[0]["observation"], allow_pickle=False)
        final_ink = np.load(directory / snapshots[-1]["ink"], allow_pickle=False)
        check(prefix + "initial_ink_blank", float(np.max(np.abs(blank_ink))) <= 1e-12)
        check(prefix + "blank_camera_calibrated", abs(float(blank_camera.mean())) <= BLANK_CAMERA_MEAN_LIMIT
              and float(np.abs(blank_camera).mean()) <= BLANK_CAMERA_MAE_LIMIT)
        check(prefix + "actual_ink_deposited", float(final_ink.mean()) > MIN_FINAL_INK_MEAN)
        check(prefix + "group_boundaries_and_observation_pauses_retained",
              len(snapshots) == len(batches) + 1 == stats["batches"] + 1
              and all(s["strokes"] == sum(len(g["strokes"]) for g in batches[:i])
                      for i, s in enumerate(snapshots)))
        pauses_retained = len(snapshots) > 1
        for before, after in zip(snapshots, snapshots[1:]):
            phases = dict.fromkeys(("draw", "survey", "settle"), 0)
            for index in range(before["control_steps"], after["control_steps"]):
                phase = rows[index]["phase"]
                if phase in phases:
                    phases[phase] += 1
            pauses_retained &= phases["draw"] > 0 and phases["survey"] > 0 and phases["settle"] >= SETTLE_ROWS
        check(prefix + "physical_survey_and_settling_between_groups", pauses_retained)
        check(prefix + "bounded_stroke_budget", 0 < stats["strokes"] <= settings.max_strokes)
        check(prefix + "no_ik_failures_or_arm_contacts", stats["ik_nonconverged"] == 0
              and stats["arm_contact_steps"] == 0
              and all(r["ik_converged"] and r["arm_contacts"] == 0 for r in rows))
        check(prefix + "finite_control_trace", bool(rows) and all(
            np.isfinite(value) for row in rows for value in row.values() if isinstance(value, (float, int))))
        joints = np.asarray([[r[f"q{j}_rad"] for j in range(6)] for r in rows])
        check(prefix + "actual_joint_motion", bool(rows)
              and float(np.max(np.ptp(joints, axis=0))) > MIN_JOINT_EXCURSION_RAD)
        check(prefix + "bounded_active_force_correction", bool(rows)
              and 1e-6 < max(abs(r["offset_mm"]) for r in rows) <= FORCE_SETTINGS.max_offset * 1000 + 1e-9
              and any(r["target_force_N"] > 0 and r["measured_force_N"] > 0 for r in rows))
        check(prefix + "finite_camera_observations", all(
            np.isfinite(np.load(directory / s["observation"], allow_pickle=False)).all() for s in snapshots))
        reads = json.loads((directory / "feedback_reads.json").read_text(encoding="utf-8"))
        check(prefix + "feedback_read_audit_count", len(reads) == stats["feedback_reads"])
        by_index = {snapshot["index"]: snapshot for snapshot in snapshots}
        check(prefix + "feedback_read_audit_matches_saved_observations", all(
            read["read"] == index + 1 and read["snapshot"] in by_index
            and read["shape"] == list(GRID_SHAPE)
            and read["observation_sha256"] == by_index[read["snapshot"]]["observation_sha256"]
            for index, read in enumerate(reads)))
        check(prefix + "observation_digests_match_saved_grids", all(
            hashlib.sha256(np.load(directory / s["observation"], allow_pickle=False).tobytes()).hexdigest()
            == s["observation_sha256"] for s in snapshots))
        if case["id"] == "model_planned":
            check(prefix + "no_physical_camera_reads_in_planning", stats["feedback_reads"] == 0
                  and stats["planner_read_calls"] > 0)
        else:
            check(prefix + "genuine_camera_feedback_calls", stats["feedback_reads"] == stats["planner_read_calls"] > 0
                  and any(g["camera_feedback_reads_before"] > 0 and g["camera_snapshot_before"] > 0 for g in batches))
            check(prefix + "decisions_link_to_consumed_camera_readings", all(
                reads[g["camera_feedback_reads_before"] - 1]["snapshot"] == g["camera_snapshot_before"]
                and reads[g["camera_feedback_reads_before"] - 1]["observation_sha256"]
                == g["camera_observation_sha256"]
                for g in batches if g["camera_feedback_reads_before"] > 0))
    initial_left = [s for g in groups[0] if g["planning_reads_before"] == 0 for s in g["strokes"]]
    initial_right = [s for g in groups[1] if g["planning_reads_before"] == 0 for s in g["strokes"]]
    check("same_pre_observation_drawing_decisions", initial_left == initial_right)
    check("post_observation_coordinates_or_forces_differ", decision["changed_coordinates_or_forces"] > 0)
    return dict(passed=not failed, checks=passed, failures=failed)


def write_batches(output: Path, cases: list[dict]) -> None:
    fields = ["case", "index", "strokes", "control_steps", "time_s", "ink_mae", "ink_blurred_mae",
              "camera_mae", "camera_blurred_mae", "camera_ink_mae", "camera_mean", "ink_mean"]
    with (output / "batches.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            for snapshot in case["snapshots"]:
                writer.writerow(dict(case=case["id"], **{key: snapshot[key] for key in fields[1:]}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / f"camera_feedback_{stamp}",
                        help="New output directory; existing results are never overwritten")
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists: {output}. Choose a new --output directory.")

    root = ROOT / "UR3Draw"
    brush, nominal = BrushConfig.load(root / BRUSH), PencilConfig.load(root / PENCIL)
    physical = replace(nominal, wear_coefficient=nominal.wear_coefficient * DEPOSITION_GAIN)
    planning_cell = Workcell(root, brush, nominal, PencilSetup.plain())
    physical_cell = Workcell(root, brush, physical, PencilSetup.plain())
    settings, target = planner_settings(), make_target()
    centre = np.asarray(planning_cell.canvas.canvas_map.ur3_centre_xy, dtype=float)
    placement = GlyphPlacement(top_left_xy=centre - BOX_SIZE_M / 2.0, size=BOX_SIZE_M)
    box = SketchBox(planning_cell, nominal, placement, target.shape)
    builder = GlideTargetBuilder(planning_cell.canvas, nominal, settings.motion, settings.contour_force, settings.glide)
    preplanned = RecordedSource(ReplaySource(planning_cell), settings.contour_force, retain_plans=True)
    _, goal, ceiling = plan_with_goal(settings, planning_cell, nominal, preplanned, target, placement)
    save_darkness(output / "input.png", target.darkness)
    save_darkness(output / "goal.png", goal)
    np.save(output / "goal.npy", goal, allow_pickle=False)

    cases, traces, local_checks, groups = [], [], [], []
    for case_id, replay in (("model_planned", preplanned), ("camera_feedback", None)):
        case, trace, checks, decisions = run_case(output, case_id, settings, planning_cell, physical_cell,
                                                 nominal, builder, box, target, placement, replay, goal)
        cases.append(case)
        traces.append(trace)
        local_checks.append(checks)
        groups.append(decisions)
        print(f"{case['label']}: {case['execution']['strokes']} strokes; "
              f"ink MAE {case['metrics']['final_ink_mae']:.6f}; "
              f"1 mm blurred MAE {case['metrics']['final_ink_blurred_mae']:.6f}", flush=True)
    decision = changed_decisions(*groups)
    validation = validate(output, cases, traces, local_checks, groups, settings, decision)
    nominal_record, physical_record = asdict(nominal), asdict(physical)
    mismatch_only = {name for name, value in nominal_record.items()
                     if value != physical_record[name]} == {"wear_coefficient"}
    if not mismatch_only:
        validation["passed"] = False
        validation["failures"].append("only_graphite_transfer_coefficient_differs")
    else:
        validation["checks"].append("only_graphite_transfer_coefficient_differs")
    write_batches(output, cases)
    summary = dict(
        schema_version=1, experiment="UR3 camera feedback under hidden pencil deposition inefficiency",
        environment=dict(python=platform.python_version(), platform=platform.system(), architecture=platform.machine(),
                         mujoco=mujoco.__version__, numpy=np.__version__, scipy=version("scipy"),
                         pillow=version("Pillow"), scikit_image=version("scikit-image"),
                         upstream_commit=subprocess.check_output(
                             ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()),
        protocol=dict(sensor_enabled=True, camera_size=list(FEEDBACK_SIZE), camera="cam_high",
                      camera_pose="Original upstream calibrated pose and FOV; no overview reframing",
                      deposition_gain=DEPOSITION_GAIN, nominal_pencil=nominal_record, physical_pencil=physical_record,
                      pencil_wear=False, sharpening=False, stations=False, pencil_length_known=True,
                      box_size_mm=BOX_SIZE_M * 1000, grid_shape=list(target.shape), blur_sigma_mm=BLUR_SIGMA_MM,
                      blur_mode="reflect", blur_truncate_sigma=4.0, darkness_units="Dimensionless, 0 paper / 1 black",
                      score_reference="Exact ToneGoal.goal array returned inside upstream LoopPlanner.plan",
                      goal_ceiling=ceiling, goal_sha256=hashlib.sha256(goal.tobytes()).hexdigest(),
                      target=asdict(target.source), target_name=target.name, input_darkness_sha256=target.checksum(),
                      placement=dict(top_left_xy_m=placement.top_left_xy.tolist(), size_m=placement.size),
                      planner=dict(kind="loop", **asdict(settings)), force_loop_enabled=True,
                      force_loop=asdict(FORCE_SETTINGS), force_noise_seed=FORCE_SEED,
                      sensor_seed=cases[0]["camera"]["sensor_seed"], camera_source=cases[0]["camera"],
                      control_hz=CONTROL_FREQ, physics_substeps=SUBSTEPS, settle_rows=SETTLE_ROWS,
                      survey_xy_m=list(SURVEY_XY), survey_height_m=SURVEY_HEIGHT,
                      settings_selection="Fixed before execution; no outcome-based tuning",
                      baseline="Nominal ReplaySource iterative planning completed before any physical execution; "
                               "each original SketchPlan group executed with survey and camera capture, never read by planner",
                      feedback="LoopPlanner receives signed calibrated camera grids only; actual ink is scoring-only",
                      validation_thresholds=dict(blank_camera_absolute_mean=BLANK_CAMERA_MEAN_LIMIT,
                          blank_camera_mae=BLANK_CAMERA_MAE_LIMIT, minimum_joint_excursion_rad=MIN_JOINT_EXCURSION_RAD,
                          minimum_final_ink_mean=MIN_FINAL_INK_MEAN)),
        input_image="input.png", goal_image="goal.png", goal_array="goal.npy",
        validation=validation, decision_comparison=decision,
        limitations=["Simulation only, not physical robot footage or hardware validation.",
                     "One procedural target and one paired seed sequence; no statistical robustness claim.",
                     "Graphite transfer mismatch is not mechanical pencil wear; geometry and compliance are unchanged.",
                     "Both conditions retain wrist-force feedback, including the model-planned condition.",
                     "Camera feedback can change stroke counts and simulated duration within the same maximum budget.",
                     "Camera snapshots are batch observations, not continuous video.",
                     "Negative or mixed score differences are retained; validation does not require improvement.",
                     "Synthetic paper force sensing does not model all physical arm-contact dynamics."],
        cases=cases)
    write_json(output / "summary.json", summary)
    render_report(output)
    if not validation["passed"]:
        raise SystemExit("Protocol validation failed: " + ", ".join(validation["failures"]))
    print(f"PASS: {len(validation['checks'])} protocol checks.\nResults: {output}")


if __name__ == "__main__":
    main()

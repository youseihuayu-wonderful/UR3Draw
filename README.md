# UR3Draw - English Learning Viewer

An independent, English-language learning interface for reproducing UR3 brush writing and pencil force-feedback and camera-feedback experiments with MuJoCo 3.17.0. The live viewer runs robot dynamics for either brush writing or camera-feedback pencil drawing; neither mode plays a prerecorded animation.

The simulation uses [UR3Draw as an upstream dependency](https://github.com/luo-jingw/UR3Draw). This repository contains the learning interface and launch tools, not a redistributed copy of the upstream source, task data or research history. Setup downloads those dependencies at fixed revisions into a Git-ignored directory.

## Simulation demo

![UR3 brush-writing simulation with workcell, wrist-camera and executed-ink views](media/ur3-simulation.gif)

Recorded from MuJoCo physics steps, not a physical robot. The animation plays at 10 frames per simulated second and loops for preview; the interactive viewer does not automatically restart completed runs.

## What runs

- A dual-UR3 workcell, with the right arm executing the five-stroke Yong glyph, Unicode `U+6C38`.
- The upstream glyph planner, inverse kinematics, joint servos and MuJoCo dynamics.
- Ink generated from the **executed** brush-tip trajectory using the upstream footprint model.
- Live workcell, wrist-camera and ink views in a local browser.
- Start, pause, resume and reset controls, plus actual joint angles, tool-tip tracking error and collision counts.
- An optional live pencil mode: execute strokes, move to the observation pose, capture the paper and plan the next batch from calibrated camera pixels.

Physics runs on the CPU. Rendering still requires an OpenGL context. No trained neural policy, CUDA, PyTorch or physical robot is required for this demonstration. The brush is a footprint model, not a full bristle or fluid simulation.

## Requirements

The live viewer has been exercised on macOS arm64 with Python 3.12 and MuJoCo 3.17.0. Linux graphics configurations have not been verified for this wrapper.

Install Git, curl, `sha256sum` and [uv](https://docs.astral.sh/uv/). On macOS, Homebrew can provide the latter two tools:

```bash
brew install uv coreutils
```

## Install and run

```bash
gh repo clone youseihuayu-wonderful/UR3Draw
cd UR3Draw
bash setup.sh
bash run.sh
```

The server prints `UR3_VIEWER_READY` followed by its local URL. Open that URL in your browser. An available port is selected automatically; use `bash run.sh --port 8765` to request a specific port.

Setup installs Python dependencies from the upstream frozen lockfile and verifies the glyph/font downloads against the upstream SHA-256 manifest. An existing checkout at another revision, or with tracked modifications, is not overwritten. Setup does not invoke the upstream GPU/backend installation scripts.

On macOS, `run.sh` clears `MUJOCO_GL` so MuJoCo can use native CGL. It also clears `PYTHONPATH` to avoid importing another project's modules. The server binds only to `127.0.0.1`; it is not a public web service.

### Controls

| Control | Effect |
| --- | --- |
| Write Yong | In brush mode, clear ink, restore the initial pose, then execute all five strokes. |
| Start drawing | In camera mode, clear the previous run and begin camera-fed pencil drawing. |
| Pause | Stop physics stepping and camera captures; retain the current state and images. |
| Resume | Continue the paused trajectory without skipping rows. |
| Reset | Clear ink and time, restore the initial pose, and remain ready. |

The default brush trajectory has 421 control steps and 21.05 seconds of simulated time. Control targets are scheduled at 20 Hz and rendering at approximately 10 Hz. Wall-clock speed depends on the machine. Completed runs do not automatically restart.

Brush-tip error is measured against the current trajectory target after physical execution; it is not the IK solver's residual. Arm collision counts exclude brush-paper contact. These diagnostics describe simulation, not hardware validation.

## Pencil force-feedback experiment

A separate, headless experiment compares a nominal paper surface and a surface raised by **0.3 mm**, each with force feedback off and on. It reuses the upstream pencil model, wrist sensor and depth controller; this is a reproduction, not a new force-control algorithm.

The four conditions share one fixed straight-line plan, initial pose, sensor noise seed and pencil configuration. Only the simulated paper height and the feedback switch change. The controller keeps the nominal paper height; actual depth and contact-force ground truth are used only for evaluation. Pencil wear and sharpening are disabled to isolate the height disturbance.

After setup, run:

```bash
env -u PYTHONPATH -u MUJOCO_GL OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  UR3Draw/.venv/bin/python force_feedback_experiment.py
```

Each run creates a new timestamped directory under `runs/`. Use `--output PATH` to select another **new** directory; existing results are never overwritten. No camera renderer, CUDA or neural-network training is required. The live brush viewer is unchanged and can remain open.

Outputs:

- Four CSV traces containing the planned and executed tip, measured and model contact force, depth compensation, actual joints, IK status and arm contacts.
- `summary.json`: configuration, source revision, fixed-window measurements and protocol checks.
- `force_comparison.png`: sensor force, true depth error and applied compensation.
- `line_comparison.png` and four pencil crops: graphite deposited by the executed simulated tip, with the same crop and no contrast enhancement.

The scoring window is fixed in advance: drawing rows 21-100, after the first second of line motion. Full traces retain approach, pressing, settling, drawing and lift-off. Report generation can be repeated without rerunning physics:

```bash
UR3Draw/.venv/bin/python force_feedback_report.py PATH_TO_RESULTS
```

[Published measurements and CSV files](examples/force_feedback_height/) are included for inspection.

![Measured force, depth error and depth compensation across four conditions](examples/force_feedback_height/force_comparison.png)

![Executed pencil marks with identical crop and unchanged contrast](examples/force_feedback_height/line_comparison.png)

**Scope:** this is pencil-holder compensation in simulation, not brush-force control or hardware validation. The upstream synthetic paper force enters the wrist-sensor signal but is **not applied back to the arm dynamics**. One line and one noise seed do not establish robustness. Camera feedback and learned policies are not part of this experiment.

## Camera-feedback experiment

This experiment closes the outer drawing loop on **rendered camera pixels** while retaining wrist-force feedback at every control step. After each group of strokes, the arm moves to the upstream survey pose, settles, captures the paper and uses a calibrated paper reading to decide the next group. Executed ink is exported for evaluation only, never used as a substitute for the camera input.

It uses the original `cam_high` pose and field of view, the 1920-by-1080 sensor model, its photometric map and blank-paper flat field. The wide overview camera in the brush viewer is not used for sensing. Failed paper detection stops the experiment rather than silently returning a blank or stale observation.

### Live camera-feedback viewer

To watch the robot move, rather than replay the batch-snapshot animation:

```bash
bash run.sh --mode camera
```

Open the printed local URL and click **Start drawing**. The overview and wrist streams render the current robot state throughout approaching, drawing, lifting and returning to the survey pose. The goal/observation panel changes only when a new calibrated camera reading is available; the interface reports its age, drawing batch, planner reads, sensed force and depth correction.

The default `geometry` target is a shaded rectangle with a circular feature, not a finished artwork. To draw a full-composition Mona Lisa study instead:

```bash
bash run.sh --mode camera --target mona-lisa
```

This keeps the face, hands, clothing and landscape, preserves the portrait aspect ratio, and centres the drawing on the paper. The input is reduced to 256 pixels on its longer side, the drawing is 160 mm tall, and the original 16-step planner has a maximum budget of 4,000 strokes. It uses a nominal pencil rather than the geometry experiment's deliberately weakened graphite transfer. This is a grayscale pencil interpretation, not a color oil-painting reproduction or a promise of original-level facial detail.

Mona Lisa requests **8× wall-clock speed** by default. `--speed 1` selects unaccelerated scheduling; `--speed` accepts 0.25–20. Acceleration changes when control rows are scheduled, not their simulated duration: every physics row, survey move and camera observation still executes. Rendering remains approximately 10 Hz, actual throughput depends on computation, and a full portrait takes substantially longer than the geometric test. The online trajectory has no known completion time in advance.

For an independent color-layer experiment, preserving the grayscale target:

```bash
bash run.sh --mode camera --target mona-lisa-color
```

This target keeps the full RGB composition at 192 pixels on its longer side, uses a 160 mm drawing and a virtual colored-pencil tip with a 0.6 mm contact radius. The color planner selects finite-palette hatch strokes using the latest actual RGB camera reading. Each batch executes through the same IK, force controller and MuJoCo dynamics before another observation. Only actual contact deposits pigment into the paper texture; the reference image is never pasted onto the simulated paper.

Color changes occur virtually at the observation pose and are shown as a live pigment swatch. This does **not** model an automatic tool-changing mechanism. Pigments use approximate opacity layers, not spectral mixing, drying, fluid paint or validated real colored-pencil mechanics. The RGB camera reading is rectified and normalized against a real initial blank-paper capture; it is not ground-truth ink or the grayscale photometric map. Completed paintings can differ from the original colors and fine details. The original grayscale and brush modes remain separate.

The planner runs on a worker that waits for the main thread to finish each physical batch and supply the measured image. The worker never touches MuJoCo or OpenGL. Pause freezes physics and captures; resume continues without skipping rows. Reset cancels pending planner work and creates a clean run. The total online trajectory is not known in advance, so the progress bar shows the stroke budget, not a fabricated completion percentage.

The live overview uses a separate display camera and does not alter the sensing camera's calibration. Live runs retain the latest observation, not a recording or an episode-length camera buffer. Use the recorded experiment below when raw artifacts are needed. Planning and full-resolution image processing can briefly slow wall-clock motion; the displayed simulation time is authoritative.

A fast-stepped native-physics check covers motion, pause/resume/reset, camera replanning and worker cleanup:

```bash
env -u PYTHONPATH -u MUJOCO_GL OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  UR3Draw/.venv/bin/python check_camera_live.py
```

Add `--portrait-smoke` to exercise the full Mona Lisa composition at 64 pixels / 64 mm with a reduced stroke budget. This check covers uncropped loading, centred rectangular placement, aspect-preserving previews and real camera-driven replanning; it is not a visual-quality assessment of the full-sized portrait.

For color, run `check_color_live.py` with the same environment prefix. It executes a small RGB target in native physics and checks actual pigment, camera channel/region alignment, fresh-observation planning, virtual color preservation, pause/resume/reset, blank-target stopping and worker cleanup. `check_color_model.py` and `check_color_planner.py` provide isolated deposition and planning edge-case checks; their synthetic inputs are not evidence of hardware performance.

### Recorded comparison

Two conditions share the same small procedural target, nominal planner, physical pencil, force controller, seeds and maximum stroke budget:

- **Model-planned execution:** the upstream planner finishes its iterative planning against its nominal ink model before the arm runs. Every planned group still receives the same survey/capture procedure, but measured images never alter those plans.
- **Camera feedback:** the same planner reads the latest signed camera grid before planning subsequent groups.

The physical pencil transfers 60% of the nominal graphite while the planner retains the nominal tool model. This is a controlled deposition-efficiency mismatch, not mechanical pencil wear. Geometry, stiffness and length stay unchanged. The target mask is supplied by the procedural test image; this experiment does not evaluate semantic image segmentation.

```bash
env -u PYTHONPATH -u MUJOCO_GL OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  UR3Draw/.venv/bin/python camera_feedback_experiment.py
```

Results go into a new timestamped directory under `runs/`, or a new directory selected by `--output PATH`. The experiment saves lossless post-sensor RGB frames, signed observation grids, evaluation-only ink grids, control traces, planned stroke coordinates/forces and observation-read audit records. No episode-length camera buffer is retained.

Scores compare both executions with the exact tone goal constructed inside the upstream planner. Raw and predeclared 1 mm Gaussian-blurred darkness errors are reported; validation does not require the camera condition to win. Camera feedback may use a different number of strokes and simulated seconds within the same maximum budget.

[Published camera-feedback measurements](examples/camera_feedback/) include the raw artifacts and configuration. Regenerate the figures without running physics:

```bash
UR3Draw/.venv/bin/python camera_feedback_report.py PATH_TO_RESULTS
```

![Input, planner goal, executed ink and measured camera readings](examples/camera_feedback/camera_comparison.png)

![Per-batch measured errors against cumulative executed strokes](examples/camera_feedback/camera_convergence.png)

![Actual simulated camera snapshots after successive drawing batches](examples/camera_feedback/camera_progress.gif)

The animation shows discrete batch captures, not continuous robot motion or hardware footage. This remains a single-target, single-seed simulation reproduction. In particular, synthetic paper forces enter the sensor signal but do not push back on the arm dynamics.

## Optional ideal-ink preview

This is a separate, idealized replay without robot dynamics. Generate its upstream record, then render the comparison:

```bash
(
  cd UR3Draw
  env -u MUJOCO_GL .venv/bin/python scripts/write_glyphs.py \
    --chars "$(.venv/bin/python -c 'print(chr(0x6C38))')" \
    --fonts makemeahanzi --sizes 0.07 \
    --planner direction --technique ends --replay-only \
    --obs-dir runs/learn/01_yong_replay
)
UR3Draw/.venv/bin/python render_yong_preview.py
```

The comparison is written to `UR3Draw/runs/learn/01_yong_replay/yong_comparison.png`. This preview must not be mistaken for the live robot-dynamics result.

## Source layout

| File | Responsibility |
| --- | --- |
| `setup.sh` | Fetch pinned upstream checkouts, install the locked environment, and verify task data. |
| `run.sh` | Launch the local viewer with the isolated environment. |
| `ur3_sim_runtime.py` | Own the MuJoCo rig, trajectory execution and executed-tip ink. |
| `ur3_camera_runtime.py` | Step live pencil dynamics and coordinate camera-fed planning without blocking controls. |
| `camera_targets.py` | Reproducible geometric, grayscale and RGB portrait profiles. |
| `color_planner.py` | Finite-palette, camera-guided color-layer stroke planning. |
| `color_feedback_runtime.py` | Executed-contact pigment layers and rectified RGB camera feedback. |
| `media/mona-lisa.jpg` | Public-domain reference image for the portrait target. |
| `check_camera_live.py` | Exercise actual live-runtime motion, control transitions, observations and cancellation. |
| `check_color_live.py` | Exercise actual color contact, RGB camera feedback, virtual changes and control boundaries. |
| `check_color_model.py`, `check_color_planner.py` | Isolated pigment and color-planning edge cases. |
| `ur3_sim_viewer.py` | Main-thread physics/rendering, queued HTTP controls, SSE state and JPEG streams. |
| `ur3_sim_viewer.html` | English-language live interface. |
| `render_yong_preview.py` | Render the optional saved ideal-ink comparison. |
| `force_feedback_experiment.py` | Run and validate the four pencil force-feedback conditions. |
| `force_feedback_report.py` | Render curves and pencil comparisons from saved measurements. |
| `camera_feedback_experiment.py` | Compare model-planned and camera-fed drawing with an unknown graphite-transfer mismatch. |
| `camera_feedback_runtime.py` | Share incremental arm/force execution and calibrated observations between recorded and live runs. |
| `camera_feedback_report.py` | Render image comparisons, convergence curves and a camera-snapshot animation. |
| `examples/force_feedback_height/` | Published force-feedback CSV traces, summary and result images. |
| `examples/camera_feedback/` | Published camera frames, observation grids, plans, traces and result figures. |

The physics and OpenGL contexts stay on the main thread. HTTP threads only enqueue commands and serve immutable state/image snapshots. No episode-length camera buffer is retained.

## Local HTTP interface

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/state` | Current measured state. |
| POST | `/api/control` | JSON such as `{"action":"start"}`; actions are `start`, `pause`, `resume`, `reset`. |
| GET | `/events` | Server-sent state events. |
| GET | `/stream/overview`, `/stream/wrist`, `/stream/ink` | Live MJPEG views. |
| GET | `/frame/overview.jpg`, `/frame/wrist.jpg`, `/frame/ink.jpg` | Most recently rendered JPEG snapshots. |

A control response of HTTP 202 means the command is queued. The published simulation state confirms execution. Cross-origin browser control requests are rejected.

## Artwork attribution

The bundled Mona Lisa reference is the 500-pixel-wide thumbnail of [Mona Lisa, by Leonardo da Vinci, from C2RMF retouched](https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg) on Wikimedia Commons. The painting is by Leonardo da Vinci; the photographic source is C2RMF, and the digital enhancement is credited to Dcoetzee. The Commons file page identifies the painting and faithful reproduction as public domain and records the retoucher's worldwide public-domain release. The downloaded reference is kept whole; grayscale conversion and resizing occur when the target is loaded.

## Upstream pins and attribution

| Dependency | Revision |
| --- | --- |
| [UR3Draw](https://github.com/luo-jingw/UR3Draw) | `3b7bccbb0dd0ff9b1e4ec3fbfbb31fc24cbc7d5f` |
| [Qxjyqzw / BURGER](https://github.com/Qxjyqzw/BURGER) | `dc9f782e432a4b3c2a3a319a4a57286fc8922225` |

These are fixed reproduction versions, not a claim to track the latest upstream work. The wrapper changes overview-camera framing in memory but does not edit upstream source or robot assets. The published text and interface are English; the calligraphy target remains task data downloaded separately.

Upstream code, robot assets, fonts and glyph data retain their original authorship and terms. Their sources and license notices remain in the downloaded upstream checkout and data directories. This repository does not claim authorship of the original UR3Draw research or reproduce every drawing experiment from that project.

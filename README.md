# UR3Draw - English Learning Viewer

An independent, English-language learning interface for reproducing a UR3 brush-writing simulation with MuJoCo 3.17.0. It runs real robot dynamics and renders the resulting brush motion; it is not a prerecorded animation.

The simulation uses [UR3Draw as an upstream dependency](https://github.com/luo-jingw/UR3Draw). This repository contains the learning interface and launch tools, not a redistributed copy of the upstream source, task data or research history. Setup downloads those dependencies at fixed revisions into a Git-ignored directory.

## Simulation demo

![UR3 brush-writing simulation with workcell, wrist-camera and executed-ink views](media/ur3-simulation.gif)

Recorded from MuJoCo physics steps, not a physical robot. The animation plays at 10 frames per simulated second and loops for preview; the interactive viewer does not automatically restart completed runs.

## What runs

- A dual-UR3 workcell, with the right arm executing the five-stroke Yong glyph, Unicode `U+6C38`.
- The upstream glyph planner, inverse kinematics, joint servos and MuJoCo dynamics.
- Ink generated from the **executed** brush-tip trajectory using the upstream footprint model.
- Live workcell, wrist-camera and ink views in a local browser.
- Start, pause, resume and reset controls, plus actual joint angles, brush-tip tracking error, collision counts and ink coverage.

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
| Write Yong | Clear ink, restore the initial pose, then execute all five strokes. |
| Pause | Stop physics stepping and retain the current state and images. |
| Resume | Continue the paused trajectory without skipping rows. |
| Reset | Clear ink and time, restore the initial pose, and remain ready. |

The default trajectory has 421 control steps and 21.05 seconds of simulated time. Control targets are scheduled at 20 Hz and rendering at approximately 10 Hz. Wall-clock speed depends on the machine. Completed runs do not automatically restart.

Brush-tip error is measured against the current trajectory target after physical execution; it is not the IK solver's residual. Arm collision counts exclude brush-paper contact. These diagnostics describe simulation, not hardware validation.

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
| `ur3_sim_viewer.py` | Main-thread physics/rendering, queued HTTP controls, SSE state and JPEG streams. |
| `ur3_sim_viewer.html` | English-language live interface. |
| `render_yong_preview.py` | Render the optional saved ideal-ink comparison. |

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

## Upstream pins and attribution

| Dependency | Revision |
| --- | --- |
| [UR3Draw](https://github.com/luo-jingw/UR3Draw) | `3b7bccbb0dd0ff9b1e4ec3fbfbb31fc24cbc7d5f` |
| [Qxjyqzw / BURGER](https://github.com/Qxjyqzw/BURGER) | `dc9f782e432a4b3c2a3a319a4a57286fc8922225` |

These are fixed reproduction versions, not a claim to track the latest upstream work. The wrapper changes overview-camera framing in memory but does not edit upstream source or robot assets. The published text and interface are English; the calligraphy target remains task data downloaded separately.

Upstream code, robot assets, fonts and glyph data retain their original authorship and terms. Their sources and license notices remain in the downloaded upstream checkout and data directories. This repository does not claim authorship of the original UR3Draw research or reproduce every drawing experiment from that project.

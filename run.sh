#!/usr/bin/env bash
# Run the local viewer with the upstream project's isolated Python environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$ROOT/UR3Draw/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "The simulation environment is missing. Run bash setup.sh first." >&2
  exit 1
fi
unset PYTHONPATH
if [[ "$(uname -s)" == "Darwin" ]]; then
  # MuJoCo uses its native CGL context on macOS, not Linux EGL.
  unset MUJOCO_GL
fi
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec "$PYTHON" -u "$ROOT/ur3_sim_viewer.py" "$@"

#!/usr/bin/env bash
# Install the pinned CPU simulation stack without changing an existing checkout.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UPSTREAM="$ROOT/UR3Draw"

for dependency in git uv curl sha256sum; do
  if ! command -v "$dependency" >/dev/null 2>&1; then
    echo "Missing prerequisite: $dependency. See README.md before running setup." >&2
    exit 1
  fi
done

checkout_pin() (
  local url="$1" revision="$2" directory="$3" temporary
  if [[ -e "$directory" ]]; then
    if [[ ! -e "$directory/.git" ]]; then
      echo "Refusing to replace a non-Git directory: $directory" >&2
      exit 1
    fi
    if [[ "$(git -C "$directory" rev-parse HEAD)" != "$revision" ]]; then
      echo "Existing checkout must be at $revision: $directory" >&2
      exit 1
    fi
    if ! git -C "$directory" diff --quiet || ! git -C "$directory" diff --cached --quiet; then
      echo "Existing checkout has tracked changes; leaving it untouched: $directory" >&2
      exit 1
    fi
    echo "Using pinned checkout: $directory"
    exit 0
  fi
  mkdir -p "$(dirname "$directory")"
  temporary="$(mktemp -d "${directory}.download.XXXXXX")"
  trap 'rm -rf "$temporary"' EXIT
  git init --quiet "$temporary"
  git -C "$temporary" remote add origin "$url"
  git -C "$temporary" fetch --quiet --depth 1 origin "$revision"
  git -C "$temporary" checkout --quiet --detach FETCH_HEAD
  mv "$temporary" "$directory"
)

checkout_pin https://github.com/luo-jingw/UR3Draw.git \
  3b7bccbb0dd0ff9b1e4ec3fbfbb31fc24cbc7d5f "$UPSTREAM"
checkout_pin https://github.com/Qxjyqzw/BURGER.git \
  dc9f782e432a4b3c2a3a319a4a57286fc8922225 "$UPSTREAM/third_party/BURGER"

# Default dependencies only: no CUDA, PyTorch, Isaac or LIBERO installation.
(cd "$UPSTREAM" && uv sync --frozen --python 3.12)
bash "$UPSTREAM/scripts/fetch_glyph_data.sh"
printf '\nSetup complete. Start the viewer with: bash "%s/run.sh"\n' "$ROOT"

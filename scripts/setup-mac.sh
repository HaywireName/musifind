#!/bin/bash
# MusiFind one-time setup for macOS (Apple Silicon). Also works on Linux.
# Easier: double-click "Start MusiFind.command" in the main folder; it runs this when needed.
# By hand:  bash scripts/setup-mac.sh
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

step() { printf '\n\033[36m==> %s\033[0m\n' "$1"; }
fail() { printf '\n\033[31mSetup failed: %s\033[0m\n' "$1"; exit 1; }
run()  { "$@" || fail "this command did not work: $*"; }

PYTHON="${MUSIFIND_PYTHON:-}"
if [ -z "$PYTHON" ]; then
    for c in python3.12 python3.13 python3; do
        if command -v "$c" >/dev/null 2>&1 &&
           "$c" -c 'import sys; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13)) else 1)' 2>/dev/null; then
            PYTHON="$c"; break
        fi
    done
fi
[ -n "$PYTHON" ] || fail "Python 3.12 was not found. On a Mac install it with:  brew install python@3.12"

step "Creating the Python environment in backend/.venv (using $PYTHON)"
VENV="$ROOT/backend/.venv"
if [ ! -x "$VENV/bin/python" ]; then run "$PYTHON" -m venv "$VENV"; fi
PY="$VENV/bin/python"
run "$PY" -m pip install --upgrade pip

step "Installing PyTorch"
# The standard macOS build uses the Apple GPU (MPS) automatically on M1 and newer.
run "$PY" -m pip install torch torchaudio

step "Installing backend and processing packages"
run "$PY" -m pip install -r backend/requirements.txt
run "$PY" -m pip install -r packages/musifind_separation/requirements.txt
run "$PY" -m pip install -r packages/requirements-transcribe.txt
# basic-pitch pins TensorFlow (no Python 3.12 wheel); it runs on its bundled ONNX model instead.
run "$PY" -m pip install --no-deps basic-pitch==0.4.0

step "Checking which device isolation will use"
(cd packages && "$PY" -m musifind_separation.benchmark --check) ||
    printf '\033[33mNote: the check above reported a problem; MusiFind still runs, possibly on the CPU.\033[0m\n'

step "Building the web page"
(cd frontend && npm ci && npm run build) || fail "building the web page (npm ci / npm run build) did not work"

printf '\n\033[32mSetup finished. Start MusiFind by double-clicking "Start MusiFind.command" in the MusiFind folder.\033[0m\n'

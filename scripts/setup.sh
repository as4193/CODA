#!/bin/sh
# Create .venv with Python 3.11 and the pinned packages of requirements.lock.
# Uses uv if available (it also downloads Python 3.11), else python3.11 -m venv + pip.
# On Linux, torch is taken from the PyTorch CPU index (the default PyPI build pulls ~3 GB of CUDA).
set -e
cd "$(dirname "$0")/.."
if [ -x .venv/bin/python ] && .venv/bin/python -c "import tensorflow, onnxruntime, esp_ppq" 2>/dev/null; then
  echo "setup: .venv already complete"; exit 0
fi
CPU_TORCH=""
[ "$(uname -s)" = Linux ] && CPU_TORCH="--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match"
# uv keeps a cache in ~/.cache; if that is not writable, use a cache inside the repo
if [ -z "${UV_CACHE_DIR:-}" ] && ! { mkdir -p "$HOME/.cache/uv" 2>/dev/null && [ -w "$HOME/.cache/uv" ]; }; then
  export UV_CACHE_DIR="$PWD/.uv-cache"
fi
echo "setup: installing Python 3.11 and about 1.5 GB of pinned packages (first time only: 5-30 minutes)"
if command -v uv >/dev/null 2>&1; then
  uv venv -q --python 3.11 .venv
  # shellcheck disable=SC2086
  uv pip install --python .venv/bin/python $CPU_TORCH -r requirements.lock
elif command -v python3.11 >/dev/null 2>&1; then
  python3.11 -m venv .venv
  .venv/bin/python -m pip install -q --upgrade pip
  [ "$(uname -s)" = Linux ] && .venv/bin/python -m pip install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/python -m pip install -r requirements.lock
else
  echo "setup: needs Python 3.11 or uv (https://docs.astral.sh/uv/: curl -LsSf https://astral.sh/uv/install.sh | sh)"
  exit 1
fi
.venv/bin/python -c "import tensorflow as tf, onnxruntime, esp_ppq; print('setup: ok, TensorFlow', tf.__version__)"

#!/usr/bin/env bash
# Create a Python 3.12 venv with PyTorch 2.15.0+cu132 and TorchTitan 0.4.0.
# Works on both devbox (ensurepip present) and sfagg-gpu (system pip only) images.
set -euo pipefail

VENV_DIR="${1:-.venv}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.cloud.tencent.com/pypi/simple}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://mirror.nju.edu.cn/pytorch/whl/cu132}"

if ! python3 -m venv "$VENV_DIR" >/dev/null 2>&1; then
  rm -rf "$VENV_DIR"
  python3 -m venv --without-pip "$VENV_DIR"
  SP="$VENV_DIR/lib/python3.12/site-packages"
  mkdir -p "$SP"
  shopt -s nullglob
  for p in /usr/lib/python3/dist-packages/pip /usr/lib/python3/dist-packages/pip-*.dist-info; do
    cp -a "$p" "$SP/"
  done
  shopt -u nullglob
fi

"$VENV_DIR/bin/python" -m pip install --no-cache-dir \
  --index-url "$TORCH_INDEX_URL" --extra-index-url "$PIP_INDEX_URL" \
  "torch==2.15.0+cu132"
"$VENV_DIR/bin/python" -m pip install --no-cache-dir \
  --index-url "$PIP_INDEX_URL" \
  "torchtitan==0.4.0" "tokenizers==0.23.2" "tyro>=1.0.5"
"$VENV_DIR/bin/python" -m pip check

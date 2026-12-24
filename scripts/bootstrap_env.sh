#!/usr/bin/env bash
# Create a Python 3.12 venv with PyTorch 2.15.0+cu132 and TorchTitan 0.4.0.
# Mirrors verified from the H3C k8s GPU nodes; override PIP_INDEX_URL if needed.
set -euo pipefail

VENV_DIR="${1:-.venv}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.cloud.tencent.com/pypi/simple}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://mirror.nju.edu.cn/pytorch/whl/cu132}"

python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --no-cache-dir \
  --index-url "$PIP_INDEX_URL" --extra-index-url "$TORCH_INDEX_URL" \
  "torch==2.15.0+cu132" "torchtitan==0.4.0" "tokenizers==0.23.2"
"$VENV_DIR/bin/python" -m pip check

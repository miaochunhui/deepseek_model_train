#!/usr/bin/env bash
# Launch the 8-GPU single-node C4 1-minute training with upstream TorchTitan 0.4.0.
# Default CONFIG is deepseek_v4_c4_8gpu_optimized (DDP replicate=8, tuned prefetch).
# Usage: TRAIN_STEPS=100 NGPU=8 bash scripts/run_train_8gpu.sh
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export NGPU="${NGPU:-8}"
export MODULE="${MODULE:-recipes.c4_v4_gpu}"
export CONFIG="${CONFIG:-deepseek_v4_c4_8gpu_optimized}"
export C4_DATA_FILE="${C4_DATA_FILE:-$REPO_ROOT/data/c4_test/data.json}"
export TOKENIZER_DIR="${TOKENIZER_DIR:-$REPO_ROOT/assets/deepseek_v3}"
export DUMP_FOLDER="${DUMP_FOLDER:-$REPO_ROOT/outputs}"
# H3C container/driver combination hangs in NCCL P2P/CUMEM init; disabling P2P
# keeps 8-rank collectives working (verified with 8-rank all_reduce).
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
mkdir -p logs "$DUMP_FOLDER"

exec "$PYTHON_BIN" -m torch.distributed.run \
  --nnodes=1 --nproc_per_node="$NGPU" \
  --rdzv_backend=c10d --rdzv_endpoint=localhost:0 \
  --local-ranks-filter=0 --role rank --tee 3 \
  -m torchtitan.train --module "$MODULE" --config "$CONFIG" "$@"

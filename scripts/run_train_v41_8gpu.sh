#!/usr/bin/env bash
# Launch the pruned DeepSeek-V4.1-Flash 100M 1-minute training on one 8-GPU h3c node.
# Requires: torchtitan-npu source at TORCHTITAN_NPU_ROOT patched by
# scripts/patch_v41_cuda_runtime.py, plus scripts/bootstrap_env.sh installed.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export TORCHTITAN_NPU_ROOT="${TORCHTITAN_NPU_ROOT:-/work/torchtitan-npu}"
export NGPU="${NGPU:-8}"
export MODULE="${MODULE:-recipes.c4_v41_gpu}"
export CONFIG="${CONFIG:-deepseek_v4_1_100m_c4_gpu}"
export TRAIN_STEPS="${TRAIN_STEPS:-40}"
export SEQ_LEN="${SEQ_LEN:-2048}"
export MICROBATCH_MULT="${MICROBATCH_MULT:-1}"
export DP_REPLICATE_DEGREE="${DP_REPLICATE_DEGREE:-8}"
export DP_SHARD_DEGREE="${DP_SHARD_DEGREE:-1}"
export EP_DEGREE="${EP_DEGREE:-1}"
export C4_DATA_FILE="${C4_DATA_FILE:-$REPO_ROOT/data/c4_test/data.json}"
export TOKENIZER_DIR="${TOKENIZER_DIR:-$REPO_ROOT/assets/deepseek_v3}"
export DUMP_FOLDER="${DUMP_FOLDER:-$REPO_ROOT/outputs/v41f_100m}"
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

#!/usr/bin/env bash
# Optimized DeepSeek-V4.1-Flash ~100M 8-GPU run (wide4_topk6 default, ~61s).
# Requires: TORCHTITAN_NPU_ROOT patched by scripts/patch_v41_cuda_runtime.py,
# scripts/bootstrap_env.sh venv, C4 test data + tokenizer in the repo.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/work/venv/bin/python}"
export TORCHTITAN_NPU_ROOT="${TORCHTITAN_NPU_ROOT:-/work/torchtitan-npu}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export NGPU="${NGPU:-8}"
export MODULE="${MODULE:-recipes.c4_v41_gpu}"
export CONFIG="${CONFIG:-deepseek_v4_1_100m_c4_gpu}"

# Model / batch defaults: main configuration from results/optimization_v41f_100m_opt.
export V41_VARIANT="${V41_VARIANT:-wide4_topk6}"       # or wide4_topk8 for utilization upper bound
export SEQ_LEN="${SEQ_LEN:-2048}"
export MICROBATCH_MULT="${MICROBATCH_MULT:-12}"        # 24,576 tokens / DP rank / step
export TRAIN_STEPS="${TRAIN_STEPS:-140}"
export LOG_FREQ="${LOG_FREQ:-10}"
export DP_REPLICATE_DEGREE="${DP_REPLICATE_DEGREE:-8}"
export DP_SHARD_DEGREE="${DP_SHARD_DEGREE:-1}"
export EP_DEGREE="${EP_DEGREE:-1}"

# Runtime optimization switches.
export COMPILE_HCPRE="${COMPILE_HCPRE:-1}"
export COMPILE_HCPOST="${COMPILE_HCPOST:-1}"
export COMPILE_INDEXER_LOSS="${COMPILE_INDEXER_LOSS:-1}"
export INDEXER_LOSS_CHUNK_SIZE="${INDEXER_LOSS_CHUNK_SIZE:-512}"
export MIXED_PRECISION_REDUCE="${MIXED_PRECISION_REDUCE:-bfloat16}"
export LOCAL_COMPILE_REGIONS="${LOCAL_COMPILE_REGIONS:-loss,fused_binary_activation,fp32_to_bf16_split,gated_rmsnorm,rope,moe_aux_loss,moe_pre_w2_weighting,deepseek_v41_qkv_projection,deepseek_v41_final_collapse}"

export C4_DATA_FILE="${C4_DATA_FILE:-$REPO_ROOT/data/c4_test/data.json}"
export TOKENIZER_DIR="${TOKENIZER_DIR:-$REPO_ROOT/assets/deepseek_v3}"
export DUMP_FOLDER="${DUMP_FOLDER:-$REPO_ROOT/outputs/v41f_100m_opt}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/work/triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/work/inductor_cache}"
export PYTHONUNBUFFERED=1
mkdir -p logs "$DUMP_FOLDER"

exec "$PYTHON_BIN" -m torch.distributed.run \
  --nnodes=1 --nproc_per_node="$NGPU" \
  --rdzv_backend=c10d --rdzv_endpoint=localhost:0 \
  --local-ranks-filter=0 --role rank --tee 3 \
  -m torchtitan.train --module "$MODULE" --config "$CONFIG" "$@"

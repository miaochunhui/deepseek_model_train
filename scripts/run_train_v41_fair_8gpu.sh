#!/usr/bin/env bash
# Fair fixed-model (~100M base40_v32k) 8-GPU runtime optimization runs.
# FAIR_MODE=baseline|opt_mb1|opt_mb4; all modes share the same model, data,
# tokenizer, optimizer, constant LR schedule (warmup 2) and LOG_FREQ=1.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

FAIR_MODE="${FAIR_MODE:-baseline}"
PYTHON_BIN="${PYTHON_BIN:-/work/venv/bin/python}"
export TORCHTITAN_NPU_ROOT="${TORCHTITAN_NPU_ROOT:-/work/torchtitan-npu}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export NGPU="${NGPU:-8}"
export MODULE="${MODULE:-recipes.c4_v41_gpu}"
export CONFIG="${CONFIG:-deepseek_v4_1_100m_c4_gpu}"
export V41_VARIANT="base40_v32k"
export SEQ_LEN="${SEQ_LEN:-2048}"
export DP_REPLICATE_DEGREE="${DP_REPLICATE_DEGREE:-8}"
export DP_SHARD_DEGREE="${DP_SHARD_DEGREE:-1}"
export EP_DEGREE="${EP_DEGREE:-1}"

# Fair fixed schedule: warmup 2 then constant LR, loss logged every step.
export LR_WARMUP_STEPS=2
export LR_DECAY_RATIO=0
export LOG_FREQ=1

case "$FAIR_MODE" in
  baseline)
    export V41_ATTN_IMPL=reference
    export MICROBATCH_MULT=1
    export TRAIN_STEPS="${TRAIN_STEPS:-40}"
    unset COMPILE_HCPRE COMPILE_HCPOST COMPILE_INDEXER_LOSS LOCAL_COMPILE_REGIONS MIXED_PRECISION_REDUCE || true
    ;;
  opt_mb1)
    export V41_ATTN_IMPL=fused
    export MICROBATCH_MULT=1
    export TRAIN_STEPS="${TRAIN_STEPS:-56}"
    export COMPILE_HCPRE=1 COMPILE_HCPOST=1 COMPILE_INDEXER_LOSS=1 INDEXER_LOSS_CHUNK_SIZE=512
    export MIXED_PRECISION_REDUCE=bfloat16
    export LOCAL_COMPILE_REGIONS="loss,fused_binary_activation,fp32_to_bf16_split,gated_rmsnorm,rope,moe_aux_loss,moe_pre_w2_weighting,deepseek_v41_qkv_projection,deepseek_v41_final_collapse"
    ;;
  opt_mb4)
    export V41_ATTN_IMPL=fused
    export MICROBATCH_MULT=4
    export TRAIN_STEPS="${TRAIN_STEPS:-48}"
    export COMPILE_HCPRE=1 COMPILE_HCPOST=1 COMPILE_INDEXER_LOSS=1 INDEXER_LOSS_CHUNK_SIZE=512
    export MIXED_PRECISION_REDUCE=bfloat16
    export LOCAL_COMPILE_REGIONS="loss,fused_binary_activation,fp32_to_bf16_split,gated_rmsnorm,rope,moe_aux_loss,moe_pre_w2_weighting,deepseek_v41_qkv_projection,deepseek_v41_final_collapse"
    ;;
  *) echo "Unknown FAIR_MODE=$FAIR_MODE (expected baseline|opt_mb1|opt_mb4)" >&2; exit 2 ;;
esac

export C4_DATA_FILE="${C4_DATA_FILE:-$REPO_ROOT/data/c4_test/data.json}"
export TOKENIZER_DIR="${TOKENIZER_DIR:-$REPO_ROOT/assets/deepseek_v3}"
export DUMP_FOLDER="${DUMP_FOLDER:-$REPO_ROOT/outputs/v41f_fair_${FAIR_MODE}}"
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

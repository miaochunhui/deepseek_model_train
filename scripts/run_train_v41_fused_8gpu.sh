#!/usr/bin/env bash
# DKA v2 fused-kernel + CUDA Graph 8-GPU run for the fixed ~100M base40_v32k model.
# Combines: SM120 Mega-Dataflow padded DeepGEMM MoE (v41_moe_mega), Tensor-Core
# register-resident online Top-K indexer (v41_tile_indexer_tc), fused HcPre bwd/fwd
# & register Sinkhorn (v41_tile_mhc_opt), SM120 Triton gather_attn (v41_attn_sm120),
# TileKernels MoE gate, forward_backward CUDA Graph, and Optimizer CUDA Graph.
#
# Requires: TORCHTITAN_NPU_ROOT patched by scripts/patch_v41_cuda_runtime.py,
# /work/venv with torch 2.15.0+cu132 / torchtitan 0.4.0 / attn-gym / tilelang 0.1.16 /
# deep_gemm 2.8.2+local, TileKernels at /work/TileKernels, and warm JIT caches.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/work/venv/bin/python}"
export TORCHTITAN_NPU_ROOT="${TORCHTITAN_NPU_ROOT:-/work/torchtitan-npu}"
export TILE_KERNELS_ROOT="${TILE_KERNELS_ROOT:-/work/TileKernels}"
export PYTHONPATH="$REPO_ROOT:$TILE_KERNELS_ROOT:$TORCHTITAN_NPU_ROOT:${PYTHONPATH:-}"
export NGPU="${NGPU:-8}"
export MODULE="${MODULE:-recipes.c4_v41_gpu}"
export CONFIG="${CONFIG:-deepseek_v4_1_100m_c4_gpu}"

export V41_VARIANT="${V41_VARIANT:-base40_v32k}"
export SEQ_LEN="${SEQ_LEN:-2048}"
export MICROBATCH_MULT="${MICROBATCH_MULT:-4}"
export TRAIN_STEPS="${TRAIN_STEPS:-264}"
export LOG_FREQ="${LOG_FREQ:-1}"
export DP_REPLICATE_DEGREE="${DP_REPLICATE_DEGREE:-8}"
export DP_SHARD_DEGREE="${DP_SHARD_DEGREE:-1}"
export EP_DEGREE="${EP_DEGREE:-1}"
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-2}"
export LR_DECAY_RATIO="${LR_DECAY_RATIO:-0}"

# DKA v2 SM120 fused kernels + forward/backward & optimizer CUDA Graphs.
export V41_ATTN_IMPL="${V41_ATTN_IMPL:-fused}"
export ATTN_SM120="${ATTN_SM120:-1}"
export MHC_BACKEND="${MHC_BACKEND:-tile_opt}"
export MHC_PRENORM="${MHC_PRENORM:-deepgemm}"
export MOE_GATE="${MOE_GATE:-tile}"
export MOE_REORDER="${MOE_REORDER:-compile}"
export MOE_LINEAR="${MOE_LINEAR:-mega}"
export TILE_INDEXER="${TILE_INDEXER:-tc}"
export FIXED_ATTN_METADATA="${FIXED_ATTN_METADATA:-1}"
export DISABLE_CUDA_GRAPHS="${DISABLE_CUDA_GRAPHS:-0}"
export OPTIM_CUDA_GRAPH="${OPTIM_CUDA_GRAPH:-1}"
export NUM_PREFETCH_MICROBATCHES="${NUM_PREFETCH_MICROBATCHES:-8}"
export DG_JIT_CACHE_DIR="${DG_JIT_CACHE_DIR:-/work/dg_jit_cache}"

export MIXED_PRECISION_REDUCE="${MIXED_PRECISION_REDUCE:-bfloat16}"
export COMPILE_HCPRE="${COMPILE_HCPRE:-0}"
export COMPILE_HCPOST="${COMPILE_HCPOST:-0}"
export COMPILE_INDEXER_LOSS="${COMPILE_INDEXER_LOSS:-0}"
export INDEXER_LOSS_CHUNK_SIZE="${INDEXER_LOSS_CHUNK_SIZE:-512}"
export LOCAL_COMPILE_REGIONS="${LOCAL_COMPILE_REGIONS:-loss,fused_binary_activation,fp32_to_bf16_split,gated_rmsnorm,rope,moe_aux_loss,moe_pre_w2_weighting,deepseek_v41_qkv_projection,deepseek_v41_final_collapse}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"

export C4_DATA_FILE="${C4_DATA_FILE:-$REPO_ROOT/data/c4_test/data.json}"
export TOKENIZER_DIR="${TOKENIZER_DIR:-$REPO_ROOT/assets/deepseek_v3}"
export DUMP_FOLDER="${DUMP_FOLDER:-$REPO_ROOT/outputs/v41f_fused_v2}"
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

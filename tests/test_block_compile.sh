#!/usr/bin/env bash
# Host-side reproducer for DeepSeek-V4.1 base40_v32k full-block (BLOCK_COMPILE=1)
# compilation on 8xRTX PRO 4500 (SM120).
#
# Patches a PRIVATE /work/torchtitan-npu-bc copy:
#   1) /work/repo/scripts/patch_v41_cuda_runtime.py (fused attn + EP=1 fullgraph)
#   2) scripts/patch_v41_block_compile.py (this worktree)
# Shared /work/torchtitan-npu and /work/repo recipes are not modified.
#
# Phases (override PHASES=baseline,cold,warm,control):
#   baseline   fused Tile mHC/MoE + CUDA Graph baseline, 5 steps
#   cold       BLOCK_COMPILE=1 on fresh TORCHINDUCTOR_CACHE_DIR, 5 steps
#   warm       same BLOCK_COMPILE=1 env on the populated cache, 5 steps
#   control    same reference mHC/MoE env but no BLOCK_COMPILE (numerics control)
#
# All GPU commands run behind flock /work/gpu.lock and only after /work/env_ready.
set -euo pipefail

SSH_HOST="${SSH_HOST:?set SSH_HOST for remote kubectl host}"
KCONF="${KUBECONFIG_PATH:-~/.kube/config}"
NS="${NS:-gpu-batch}"
POD="${POD:-deepseek-v41f}"
REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PATCH_SCRIPT="${PATCH_SCRIPT:-$REPO_ROOT/scripts/patch_v41_block_compile.py}"
STEPS="${STEPS:-5}"
THREADS="${THREADS:-4}"
CACHE_DIR="${CACHE_DIR:-/work/tmp/blockcompile_inductor_cold}"
PHASES="${PHASES:-baseline,cold,warm,control}"

pod_exec() {
  local cmd="$1" q
  q=$(printf '%q' "$cmd")
  ssh "$SSH_HOST" "K=$KCONF; kubectl --kubeconfig=\$K exec -n $NS $POD -- bash -lc $q"
}

pod_upload() {
  local dest="$1" src="$2"
  ssh "$SSH_HOST" "K=$KCONF; kubectl --kubeconfig=\$K exec -i -n $NS $POD -- bash -lc 'cat > $dest'" < "$src"
}

has_phase() { [[ ",$PHASES," == *",$1,"* ]]; }

echo "[blockcompile] waiting for /work/env_ready..."
for _ in $(seq 1 360); do
  if pod_exec "test -f /work/env_ready"; then break; fi
  sleep 5
done
pod_exec "test -f /work/env_ready"

echo "[blockcompile] preparing private /work/torchtitan-npu-bc"
pod_upload /work/tmp/patch_v41_block_compile.py "$PATCH_SCRIPT"
pod_exec "rm -rf /work/torchtitan-npu-bc && cp -a /work/torchtitan-npu /work/torchtitan-npu-bc && cd /work/repo && python3 /work/repo/scripts/patch_v41_cuda_runtime.py /work/torchtitan-npu-bc && python3 /work/tmp/patch_v41_block_compile.py /work/torchtitan-npu-bc && echo PREP_OK"

run_train() {
  local name="$1" timeout_s="$2" extra="$3"
  local cmd="cd /work/repo && flock /work/gpu.lock -c 'timeout ${timeout_s} env TORCHTITAN_NPU_ROOT=/work/torchtitan-npu-bc ${extra} TRAIN_STEPS=${STEPS} LOG_FREQ=1 DUMP_FOLDER=/work/bench/${name} bash scripts/run_train_v41_fused_8gpu.sh' > /work/bench/${name}.log 2>&1; rc=\$?; echo ${name}_rc=\$rc; grep -E 'Training starts|Recorded CUDA graph|step:  [0-9]' /work/bench/${name}.log | tail -10; test \$rc -eq 0"
  pod_exec "$cmd"
}

if has_phase baseline; then
  echo "[blockcompile] baseline (fused Tile + CUDA Graph)"
  run_train blockcompile_baseline 600 ""
fi

BC_ENV="BLOCK_COMPILE=1 LOCAL_COMPILE_REGIONS= COMPILE_INDEXER_LOSS=0 INDEXER_LOSS_CHUNK_SIZE=8192 MHC_BACKEND=torch MOE_GATE=torch MOE_LINEAR=dense MOE_REORDER=compile FIXED_ATTN_METADATA=1 DISABLE_CUDA_GRAPHS=0 TORCHINDUCTOR_COMPILE_THREADS=${THREADS} TORCHINDUCTOR_CACHE_DIR=${CACHE_DIR}"

if has_phase cold; then
  echo "[blockcompile] cold block_compile (fresh inductor cache ${CACHE_DIR})"
  pod_exec "rm -rf ${CACHE_DIR} && mkdir -p ${CACHE_DIR}"
  run_train blockcompile_cold 1200 "$BC_ENV"
fi

if has_phase warm; then
  echo "[blockcompile] warm block_compile (populated cache ${CACHE_DIR})"
  run_train blockcompile_warm 600 "$BC_ENV"
fi

if has_phase control; then
  echo "[blockcompile] eager reference-mHC/MoE control (no block_compile)"
  CTRL_ENV="BLOCK_COMPILE=0 LOCAL_COMPILE_REGIONS= COMPILE_INDEXER_LOSS=0 INDEXER_LOSS_CHUNK_SIZE=8192 MHC_BACKEND=torch MOE_GATE=torch MOE_LINEAR=dense MOE_REORDER=compile FIXED_ATTN_METADATA=1 DISABLE_CUDA_GRAPHS=0 TORCHINDUCTOR_COMPILE_THREADS=${THREADS} TORCHINDUCTOR_CACHE_DIR=${CACHE_DIR}"
  run_train blockcompile_control 300 "$CTRL_ENV"
fi

echo "[blockcompile] logs under /work/bench/blockcompile_*.log"

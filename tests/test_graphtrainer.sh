#!/usr/bin/env bash
# Minimal upstream GraphTrainer smoke/equivalence run for DeepSeek-V4.1 base40_v32k
# on the 8-GPU pod.  Waits for /work/env_ready, prepares a private patched
# torchtitan-npu copy (/work/torchtitan-npu-gt), runs the attn-gym/make_fx probes,
# then runs GraphTrainer for GT_STEPS steps under flock /work/gpu.lock.
#
# Env overrides:
#   GT_TAG=graphtrainer      log/artifact tag
#   GT_STEPS=6               training steps (step 1..6 gives the 6 reference losses)
#   GT_TIMEOUT=2400          training timeout seconds
#   GT_MEMORY_POLICY=full    GraphTrainer compile.memory_policy
#   GT_ENABLE_PASSES=1       GraphTrainer compile.enable_passes
#   GT_PASS_PIPELINE=default GraphTrainer compile.pass_pipeline
#   GT_DISABLE_PASSES=       comma separated pass names
#   GT_INDUCTOR_COMPILATION=regional
#   GT_DISABLE_CUDA_GRAPHS=1
#   GT_MOE_LINEAR=            optional c4_v41_gpu MOE_LINEAR (recipe defaults to dense when GT_DISABLE_CUDA_GRAPHS=0)
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
WORKTREE="${WORKTREE:-$REPO_ROOT}"
SSH_HOST="${SSH_HOST:?set SSH_HOST for remote kubectl host}"
KCONF="${KUBECONFIG_PATH:-~/.kube/config}"
NS="${NS:-gpu-batch}"
POD="${POD:-deepseek-v41f}"
GT_TAG="${GT_TAG:-graphtrainer}"
GT_STEPS="${GT_STEPS:-6}"
GT_TIMEOUT="${GT_TIMEOUT:-2400}"
GT_MEMORY_POLICY="${GT_MEMORY_POLICY:-full}"
GT_ENABLE_PASSES="${GT_ENABLE_PASSES:-1}"
GT_PASS_PIPELINE="${GT_PASS_PIPELINE:-default}"
GT_DISABLE_PASSES="${GT_DISABLE_PASSES:-}"
GT_INDUCTOR_COMPILATION="${GT_INDUCTOR_COMPILATION:-regional}"
GT_DISABLE_CUDA_GRAPHS="${GT_DISABLE_CUDA_GRAPHS:-1}"
GT_MOE_LINEAR="${GT_MOE_LINEAR:-}"

pod_sh() {
  ssh "$SSH_HOST" "K=$KCONF; kubectl --kubeconfig=\$K exec -i -n $NS $POD -- bash -lc 'bash -s'"
}

pod_write() {
  local src="$1" dst="$2"
  ssh "$SSH_HOST" "K=$KCONF; kubectl --kubeconfig=\$K exec -i -n $NS $POD -- bash -lc 'cat > $dst'" < "$src"
}

wait_ready() {
  pod_sh <<'POD'
set -uo pipefail
for _ in $(seq 1 240); do
  if test -f /work/env_ready; then
    echo ENV_READY
    exit 0
  fi
  sleep 5
done
echo ENV_TIMEOUT
exit 1
POD
}

wait_ready

pod_write "$WORKTREE/recipes/c4_v41_graphtrainer.py" /work/repo/recipes/c4_v41_graphtrainer.py
pod_write "$WORKTREE/scripts/patch_v41_cuda_runtime.py" /work/repo/scripts/patch_v41_cuda_runtime.py
if test -f "$WORKTREE/scripts/patch_v41_graphtrainer.py"; then
  pod_write "$WORKTREE/scripts/patch_v41_graphtrainer.py" /work/repo/scripts/patch_v41_graphtrainer.py
fi

{
  printf 'GT_TAG=%q\n' "$GT_TAG"
  printf 'GT_STEPS=%q\n' "$GT_STEPS"
  printf 'GT_TIMEOUT=%q\n' "$GT_TIMEOUT"
  printf 'GT_MEMORY_POLICY=%q\n' "$GT_MEMORY_POLICY"
  printf 'GT_ENABLE_PASSES=%q\n' "$GT_ENABLE_PASSES"
  printf 'GT_PASS_PIPELINE=%q\n' "$GT_PASS_PIPELINE"
  printf 'GT_DISABLE_PASSES=%q\n' "$GT_DISABLE_PASSES"
  printf 'GT_INDUCTOR_COMPILATION=%q\n' "$GT_INDUCTOR_COMPILATION"
  printf 'GT_DISABLE_CUDA_GRAPHS=%q\n' "$GT_DISABLE_CUDA_GRAPHS"
  printf 'GT_MOE_LINEAR=%q\n' "$GT_MOE_LINEAR"
  cat <<'POD'
set -euo pipefail
export TORCHTITAN_NPU_ROOT=/work/torchtitan-npu-gt
export PYTHONPATH=/work/repo:/work/TileKernels:/work/torchtitan-npu-gt
export HOME=/work TMPDIR=/work/tmp
export TRITON_CACHE_DIR=/work/triton_cache
export TORCHINDUCTOR_CACHE_DIR=/work/inductor_cache
export DG_JIT_CACHE_DIR=/work/dg_jit_cache
export NCCL_P2P_DISABLE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

mkdir -p /work/bench /work/tmp
rm -rf /work/torchtitan-npu-gt
cp -a /work/torchtitan-npu /work/torchtitan-npu-gt
/work/venv/bin/python /work/repo/scripts/patch_v41_cuda_runtime.py /work/torchtitan-npu-gt
if test -f /work/repo/scripts/patch_v41_graphtrainer.py; then
  /work/venv/bin/python /work/repo/scripts/patch_v41_graphtrainer.py /work/torchtitan-npu-gt
fi

cat > /work/tmp/gt_probe.py <<'PY'
"""Confirm attn-gym reference dispatch, return_aux purity under make_fx and
fixed-metadata cu_seqlens zero-length tail handling for V4.1 GraphTrainer."""
import torch
from torch._subclasses import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from attn_gym.sparse import AuxRequest, GatherAttnAux, gather_attn
from attn_gym.sparse.gather_attn.impl import reference as ref
from torchtitan.models.common.attention.attention import (
    create_varlen_metadata_for_document,
)

torch.manual_seed(0)
dev = torch.device("cuda")
B, H, T, D, W, K = 1, 4, 32, 16, 8, 4
pool = T // 2
positions = torch.cat([torch.arange(12, device=dev), torch.arange(20, device=dev)])
fixed = create_varlen_metadata_for_document(
    positions, max_num_documents=6, max_context_length=32
).cu_seq_q
compact = torch.tensor([0, 12, 32], dtype=torch.int32, device=dev)
assert fixed.dtype == torch.int32 and fixed[-1].item() == T
lengths = torch.diff(fixed)
tail_zeros = int((lengths[2:] == 0).sum().item())
assert tail_zeros > 0, f"expected zero-length fixed-metadata tail, got {fixed.tolist()}"
fixed_k = fixed // 2
compact_k = compact // 2

q = torch.randn(B, H, T, D, device=dev, dtype=torch.bfloat16)
local_kv = torch.randn(B, 1, T, D, device=dev, dtype=torch.bfloat16)
sparse_kv = torch.randn(B, 1, pool, D, device=dev, dtype=torch.bfloat16)
picks = torch.tensor([0, 1, -1, -1], dtype=torch.long, device=dev)
kv_indices = picks.view(1, 1, K).expand(1, T, K).contiguous()
sink = torch.randn(H, device=dev, dtype=torch.float32)
scale = D**-0.5

# 1. Top-level impl="reference" string dispatch + fixed/compact tail equality.
out_fixed, aux = gather_attn(
    q, local_kv, sparse_kv, kv_indices, sink,
    sliding_window_size=W, cu_seqlens=fixed, cu_seqlens_k=fixed_k,
    scale=scale, impl="reference", return_aux=AuxRequest(lse=True),
)
assert isinstance(out_fixed, torch.Tensor)
assert isinstance(aux, GatherAttnAux) and aux.lse is not None
out_compact, lse_compact = ref.gather_attn(
    q, local_kv, sparse_kv, kv_indices, sink,
    compact, compact_k, W, True, scale=scale,
)
torch.testing.assert_close(out_fixed, out_compact, atol=1e-5, rtol=0)
torch.testing.assert_close(aux.lse, lse_compact, atol=1e-5, rtol=0)
print(f"PROBE dispatch_ok impl=reference tail_zero_lengths={tail_zeros} "
      f"fixed_len={fixed.numel()} out_diff={(out_fixed-out_compact).abs().max().item():.3e}")

# 2. return_aux object purity under FakeTensor make_fx: GatherAttnAux is consumed
#    in Python and never becomes a graph input/constant/output leaf.
def fn(q_, lkv_, skv_, ki_, sink_, cu_, cuk_):
    out, a = gather_attn(
        q_, lkv_, skv_, ki_, sink_,
        sliding_window_size=W, cu_seqlens=cu_, cu_seqlens_k=cuk_,
        scale=scale, impl="reference", return_aux=AuxRequest(lse=True),
    )
    assert isinstance(a, GatherAttnAux)
    return out, a.lse, (a.lse.float() * 0.25).sum()

args = (q, local_kv, sparse_kv, kv_indices, sink, fixed, fixed_k)
eager_vals = fn(*args)
fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
with fake_mode:
    fake_args = tuple(
        fake_mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args
    )
    gm = make_fx(fn)(*fake_args)

def _has_aux(obj):
    if isinstance(obj, GatherAttnAux):
        return True
    if isinstance(obj, (tuple, list)):
        return any(_has_aux(x) for x in obj)
    if isinstance(obj, dict):
        return any(_has_aux(k) or _has_aux(v) for k, v in obj.items())
    return False

for node in gm.graph.nodes:
    assert not _has_aux(node.args) and not _has_aux(node.kwargs), node
traced_vals = gm(*args)
for ev, tv in zip(eager_vals, traced_vals, strict=True):
    torch.testing.assert_close(tv, ev, atol=1e-5, rtol=0)
print(f"PROBE return_aux_make_fx_ok nodes={sum(1 for _ in gm.graph.nodes)} "
      f"outputs={len(traced_vals)}")

# 3. The recipe's fixed-metadata builder (patched V4.1 Config) preserves the
#    zero-length tail grid for both ratio 1 and ratio 2 pools.
from recipes.c4_v41_gpu import _install_fixed_attention_metadata  # noqa: E402
_install_fixed_attention_metadata()
from torchtitan_npu.models.deepseek_v4_1 import attention as v41_attn  # noqa: E402
for ratio in (0, 1, 2):
    cfg = v41_attn.CompressedSparseInnerAttention2.Config(
        window_size=W, softmax_scale=scale, compress_ratio=ratio, aux_loss=None
    )
    md = cfg.build_attention_metadata(
        positions, max_num_documents=6, max_context_length=32
    )
    assert md.cu_seq_q.data_ptr() != 0 and md.cu_seq_k.shape == md.cu_seq_q.shape
    assert int((torch.diff(md.cu_seq_q)[2:] == 0).sum().item()) > 0
print("PROBE fixed_metadata_v41_config_ok ratios=0,1,2")
print("PROBE_ALL_OK")
PY

set +e
flock /work/gpu.lock -c "cd /work/repo && timeout 300 /work/venv/bin/python /work/tmp/gt_probe.py" \
  > "/work/bench/gt_probe_${GT_TAG}.log" 2>&1
probe_rc=$?
set -e
echo "PROBE_RC=$probe_rc log=/work/bench/gt_probe_${GT_TAG}.log"
if test "$probe_rc" -ne 0; then
  tail -100 "/work/bench/gt_probe_${GT_TAG}.log"
  exit "$probe_rc"
fi
grep -E "PROBE" "/work/bench/gt_probe_${GT_TAG}.log"

export V41_VARIANT=base40_v32k
export SEQ_LEN=2048
export MICROBATCH_MULT=4
export TRAIN_STEPS="$GT_STEPS"
export LOG_FREQ=1
export DP_REPLICATE_DEGREE=8
export DP_SHARD_DEGREE=1
export EP_DEGREE=1
export LR_WARMUP_STEPS=2
export LR_DECAY_RATIO=0
export V41_ATTN_IMPL=reference
export FIXED_ATTN_METADATA=1
export MOE_REORDER=compile
export MAX_NUM_DOCUMENTS=128
export MIXED_PRECISION_REDUCE=bfloat16
export DISABLE_CUDA_GRAPHS="$GT_DISABLE_CUDA_GRAPHS"
if test -n "$GT_MOE_LINEAR"; then export MOE_LINEAR="$GT_MOE_LINEAR"; fi
export C4_DATA_FILE=/work/repo/data/c4_test/data.json
export TOKENIZER_DIR=/work/repo/assets/deepseek_v3
export DUMP_FOLDER="/work/bench/gt_out_${GT_TAG}"
export GT_MEMORY_POLICY GT_ENABLE_PASSES GT_PASS_PIPELINE GT_DISABLE_PASSES
export GT_INDUCTOR_COMPILATION
export TORCHINDUCTOR_COMPILE_THREADS=2
mkdir -p "$DUMP_FOLDER"

set +e
flock /work/gpu.lock -c "cd /work/repo && timeout $GT_TIMEOUT /work/venv/bin/python -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --local-ranks-filter=0 --role rank --tee 3 -m torchtitan.train --module recipes.c4_v41_graphtrainer --config deepseek_v4_1_graphtrainer_c4_gpu" \
  > "/work/bench/gt_train_${GT_TAG}.log" 2>&1
train_rc=$?
set -e
echo "TRAIN_RC=$train_rc log=/work/bench/gt_train_${GT_TAG}.log"
grep -E "Trainer is initialized|Total parameter count|Applying [0-9]+ graph passes|Pass .* took|All [0-9]+ graph passes took|step: |Training starts|Training completed|Error|Traceback|OutOfMemory|RuntimeError|AssertionError|Applied Data Parallel|Graph capture" \
  "/work/bench/gt_train_${GT_TAG}.log" | tail -160 || true
exit "$train_rc"
POD
} | pod_sh

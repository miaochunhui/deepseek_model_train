"""Fused Triton kernels for the DeepSeek-V4.1 sparse indexer and teacher loss.

Two hot paths from the fused-stack profile are addressed here:

1. ``SparseIndexerLoss._teacher`` (compressor.py): the eager / chunked reference
   gathers selected compressed keys per query chunk and evaluates
   ``sum_h exp(<q_h, k_gather> * scale - lse_h) / H`` in fp32.  The chunk loop
   emits tens of kernels per layer (hundreds per step).  ``teacher_tile`` computes
   the complete ``[T, K]`` probability target in one Triton kernel per layer,
   reading the compressed pool offsets once per metadata tensor.

2. ``InnerIndexer`` (indexer.py): the selection pass materialises
   ``scores_BLHiN = einsum("thd,nd->thn")`` at ``[T, H, N]`` (up to 67 MiB in
   bf16 for the ratio-1 layers) and reduces it with separate relu / weight-mul /
   sum kernels.  ``inner_scores_tile`` fuses the whole pass into one kernel that
   writes ``scores_BLN`` directly, preserving the reference bf16 rounding points.
   The differentiable student pass ``_student_logits`` is replaced by a fused
   Triton forward + backward (gather + per-row GEMM + weighted relu sum, and
   fp32-accumulated scatter-add into the shared index keys), avoiding the
   multi-kernel autograd graph and the slow gather backward.

All kernels have static shapes for CUDA Graph capture (no host sync, no
dynamic output shapes).  Derived per-metadata tensors (document pool offsets /
visibility intervals) are cached by tensor identity so the 38 layer calls reuse
one computation per microbatch; the tensors are produced by ordinary captured
CUDA ops, so graph replay recomputes them in place.

Integration API (called by the training recipe after model config derivation and
after any ``COMPILE_INDEXER_LOSS`` compile patch)::

    from recipes.v41_tile_indexer import install_v41_tile_indexer
    install_v41_tile_indexer()

Individual kernels are also exported for unit tests:
``tile_teacher``, ``inner_scores_tile``, ``student_logits_tile``.
"""

from __future__ import annotations

import math
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

__all__ = [
    "install_v41_tile_indexer",
    "uninstall_v41_tile_indexer",
    "tile_teacher",
    "inner_scores_tile",
    "student_logits_tile",
    "selection_params_tile",
]


# ---------------------------------------------------------------------------
# Small identity-keyed cache for derived per-metadata index tensors.
# Keeping weak references avoids holding activations alive; the value check
# (``ref() is tensor``) rejects recycled Python ids and rebuilt metadata.
# ---------------------------------------------------------------------------
_CACHE: dict = {}
_CACHE_MAX = 1024


def _cache_get(name: str, t_q: torch.Tensor, t_k: torch.Tensor | None, *key):
    k = (name, id(t_q), 0 if t_k is None else id(t_k), *key)
    entry = _CACHE.get(k)
    if entry is None:
        return None
    rq, rk, value = entry
    if rq() is t_q and (t_k is None or rk() is t_k):
        return value
    return None


def _cache_put(name: str, t_q: torch.Tensor, t_k: torch.Tensor | None, key, value):
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    k = (name, id(t_q), 0 if t_k is None else id(t_k), *key)
    _CACHE[k] = (weakref.ref(t_q), None if t_k is None else weakref.ref(t_k), value)


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------


@triton.jit
def _teacher_kernel(
    q_ptr,
    k_ptr,
    idx_ptr,
    pool_ptr,
    lse_ptr,
    pad_ptr,
    p_ptr,
    K,
    scale,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_PAD: tl.constexpr,
):
    """p[t, k] = (1/H) * sum_h exp((q[t,h] . k[gather(t,k)]) * scale - lse[t,h])."""
    t = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    local = tl.load(idx_ptr + t * K + offs_k, mask=k_mask, other=-1).to(tl.int32)
    pool = tl.load(pool_ptr + t).to(tl.int32)
    valid = k_mask & (local >= 0)
    if HAS_PAD:
        pad = tl.load(pad_ptr + t).to(tl.int32)
        valid = valid & (pad == 0)
    gather = tl.where(valid, local + pool, 0)

    offs_d = tl.arange(0, D)
    keys_ptrs = k_ptr + gather[:, None].to(tl.int64) * D + offs_d[None, :]
    load_mask = valid[:, None] & (offs_d[None, :] < D)
    keys = tl.load(keys_ptrs, mask=load_mask, other=0.0).to(tl.float32)

    p_acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for h in tl.static_range(H):
        q_h = tl.load(q_ptr + t * (H * D) + h * D + offs_d).to(tl.float32)
        dot = tl.sum(keys * q_h[None, :], axis=1)
        lse_h = tl.load(lse_ptr + t * H + h).to(tl.float32)
        logit = dot * scale - lse_h
        p_acc += tl.where(valid, tl.exp(logit), 0.0)
    p = p_acc / H
    tl.store(p_ptr + t * K + offs_k, p, mask=k_mask)


@triton.jit
def _score_block(
    q_ptr,
    k_ptr,
    w_ptr,
    t,
    offs_n,
    nmask,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROUND: tl.constexpr,
):
    """Reference dtype-rounded relaxed score for one query row and N block."""
    offs_d = tl.arange(0, D)
    load_mask = nmask[:, None] & (offs_d[None, :] < D)
    keys = tl.load(
        k_ptr + offs_n[:, None].to(tl.int64) * D + offs_d[None, :],
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for h in tl.static_range(H):
        q_h = tl.load(q_ptr + t * (H * D) + h * D + offs_d).to(tl.float32)
        dot = tl.sum(keys * q_h[None, :], axis=1)
        if ROUND:
            dot = dot.to(tl.bfloat16).to(tl.float32)
        r = tl.maximum(dot, 0.0)
        w_h = tl.load(w_ptr + t * H + h).to(tl.float32)
        if ROUND:
            prod = (r * w_h).to(tl.bfloat16).to(tl.float32)
            acc += prod
        else:
            acc += r * w_h
    if ROUND:
        acc = acc.to(tl.bfloat16).to(tl.float32)
    return acc


@triton.jit
def _scores_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    out_ptr,
    pool_ptr,
    newest_ptr,
    cand_ptr,
    T,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROUND: tl.constexpr,
    HAS_CAND: tl.constexpr,
):
    t = tl.program_id(0)
    nb = tl.program_id(1)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = offs_n < N
    ps = tl.load(pool_ptr + t).to(tl.int32)
    ne = tl.load(newest_ptr + t).to(tl.int32)
    vis = (offs_n >= ps) & (offs_n <= ne) & nmask

    if HAS_CAND:
        cand = tl.load(cand_ptr + t * N + offs_n, mask=nmask, other=0).to(tl.int32) != 0
        vis_cand = vis & cand
        any_vis = tl.sum(vis_cand.to(tl.int32), axis=0) > 0
        if any_vis:
            acc = _score_block(q_ptr, k_ptr, w_ptr, t, offs_n, nmask, N, H, D, BLOCK_N, ROUND)
            score = tl.where(vis_cand, acc, float("-inf"))
            tl.store(out_ptr + t * N + offs_n, score.to(out_ptr.dtype.element_ty), mask=nmask)
        else:
            neg_inf = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + t * N + offs_n, neg_inf, mask=nmask)
    else:
        acc = _score_block(q_ptr, k_ptr, w_ptr, t, offs_n, nmask, N, H, D, BLOCK_N, ROUND)
        score = tl.where(vis, acc, float("-inf"))
        tl.store(out_ptr + t * N + offs_n, score.to(out_ptr.dtype.element_ty), mask=nmask)


@triton.jit
def _student_fwd_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    idx_ptr,
    pool_ptr,
    out_ptr,
    K,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROUND: tl.constexpr,
):
    t = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    local = tl.load(idx_ptr + t * K + offs_k, mask=k_mask, other=-1).to(tl.int32)
    ps = tl.load(pool_ptr + t).to(tl.int32)
    valid = k_mask & (local >= 0)
    gather = tl.maximum(local + ps, 0)

    offs_d = tl.arange(0, D)
    load_mask = valid[:, None] & (offs_d[None, :] < D)
    keys = tl.load(
        k_ptr + gather[:, None].to(tl.int64) * D + offs_d[None, :],
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for h in tl.static_range(H):
        q_h = tl.load(q_ptr + t * (H * D) + h * D + offs_d).to(tl.float32)
        dot = tl.sum(keys * q_h[None, :], axis=1)
        if ROUND:
            dot = dot.to(tl.bfloat16).to(tl.float32)
        relu = tl.maximum(dot, 0.0)
        w_h = tl.load(w_ptr + t * H + h).to(tl.float32)
        if ROUND:
            acc += (relu * w_h).to(tl.bfloat16).to(tl.float32)
        else:
            acc += relu * w_h
    if ROUND:
        acc = acc.to(tl.bfloat16).to(tl.float32)
    out = tl.where(valid, acc, float("-inf"))
    tl.store(out_ptr + t * K + offs_k, out.to(out_ptr.dtype.element_ty), mask=k_mask)


@triton.jit
def _student_bwd_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    idx_ptr,
    pool_ptr,
    grad_out_ptr,
    dq_ptr,
    dk_ptr,
    dw_ptr,
    K,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROUND: tl.constexpr,
):
    t = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    local = tl.load(idx_ptr + t * K + offs_k, mask=k_mask, other=-1).to(tl.int32)
    ps = tl.load(pool_ptr + t).to(tl.int32)
    valid = k_mask & (local >= 0)
    gather = tl.maximum(local + ps, 0)

    g_out = tl.load(grad_out_ptr + t * K + offs_k, mask=k_mask, other=0.0).to(tl.float32)
    g_out = tl.where(valid, g_out, 0.0)

    offs_d = tl.arange(0, D)
    load_mask = valid[:, None] & (offs_d[None, :] < D)
    keys = tl.load(
        k_ptr + gather[:, None].to(tl.int64) * D + offs_d[None, :],
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)

    dsel = tl.zeros([BLOCK_K, D], dtype=tl.float32)
    for h in tl.static_range(H):
        q_h = tl.load(q_ptr + t * (H * D) + h * D + offs_d).to(tl.float32)
        w_h = tl.load(w_ptr + t * H + h).to(tl.float32)
        dot = tl.sum(keys * q_h[None, :], axis=1)
        if ROUND:
            dot = dot.to(tl.bfloat16).to(tl.float32)
        relu_mask = dot > 0.0
        # d(relu(dot) * w_h): g_out * w_h rounded to bf16, masked by relu.
        if ROUND:
            d_relu = (g_out * w_h).to(tl.bfloat16).to(tl.float32)
        else:
            d_relu = g_out * w_h
        d_score = tl.where(relu_mask, d_relu, 0.0)
        # dq_h = sum_k d_score[k] * key[k, :]
        dq_h = tl.sum(d_score[:, None] * keys, axis=0)
        if ROUND:
            dq_h = dq_h.to(tl.bfloat16).to(tl.float32)
        tl.store(dq_ptr + t * (H * D) + h * D + offs_d, dq_h.to(dq_ptr.dtype.element_ty))
        # dsel += d_score[k] * q_h[:]
        dsel += d_score[:, None] * q_h[None, :]
        # d(weights_h) = sum_k round_bf16(g_out[k] * relu[k])
        relu = tl.maximum(dot, 0.0)
        if ROUND:
            dw_term = (g_out * relu).to(tl.bfloat16).to(tl.float32)
        else:
            dw_term = g_out * relu
        dw_h = tl.sum(dw_term)
        tl.store(dw_ptr + t * H + h, dw_h.to(dw_ptr.dtype.element_ty))

    if ROUND:
        dsel = dsel.to(tl.bfloat16).to(tl.float32)
    # scatter-add the selected-key gradients into the shared index keys (fp32
    # accumulation buffer, converted to the key dtype by the caller).
    dk_offs = gather[:, None].to(tl.int64) * D + offs_d[None, :]
    dk_mask = valid[:, None] & (offs_d[None, :] < D)
    tl.atomic_add(dk_ptr + dk_offs, dsel, mask=dk_mask)


# ---------------------------------------------------------------------------
# Derived metadata helpers
# ---------------------------------------------------------------------------


def _compressed_pool_start(cu_seqlens: torch.Tensor, ratio: int, num_tokens: int) -> torch.Tensor:
    """``compressed_cu_seqlens(cu_seqlens, ratio)[doc_of(t)]`` as int32 ``[T]``."""
    if cu_seqlens is None:
        return torch.zeros(num_tokens, dtype=torch.int32, device="cuda")
    cached = _cache_get("pool_start", cu_seqlens, None, ratio, num_tokens)
    if cached is not None:
        return cached
    doc_T = torch.searchsorted(
        cu_seqlens[1:],
        torch.arange(num_tokens, device=cu_seqlens.device),
        right=True,
        out_int32=True,
    )
    counts = torch.diff(cu_seqlens) // ratio
    offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    out = offsets.index_select(0, doc_T).to(torch.int32).contiguous()
    _cache_put("pool_start", cu_seqlens, None, (ratio, num_tokens), out)
    return out


def selection_params_tile(
    cu_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    num_tokens: int,
    ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference ``_selection_mask`` without materialising the ``[T, N]`` bool mask.

    Returns ``(pool_start_L1, newest_L1, newest_valid_L1)`` with the reference
    shapes ``[T, 1]``.  Visibility of entry ``j`` is exactly
    ``(j >= pool_start) & (j <= newest)`` and ``newest_valid == ends > pool_start``.
    """
    cached = _cache_get("sel_params", cu_seqlens, cu_seqlens_k, ratio, num_tokens)
    if cached is not None:
        return cached
    positions = torch.arange(num_tokens, device=cu_seqlens.device)
    documents = torch.searchsorted(cu_seqlens[1:], positions, right=True)
    pool_start = cu_seqlens_k.index_select(0, documents).unsqueeze(-1)
    pool_end = cu_seqlens_k.index_select(0, documents + 1).unsqueeze(-1)
    local = (positions - cu_seqlens.index_select(0, documents)).unsqueeze(-1)
    ends = torch.minimum(pool_end, pool_start + (local + 1) // ratio)
    newest = ends - 1
    newest_valid = ends > pool_start
    result = (pool_start, newest, newest_valid)
    _cache_put("sel_params", cu_seqlens, cu_seqlens_k, (ratio, num_tokens), result)
    return result


# ---------------------------------------------------------------------------
# Standalone ops
# ---------------------------------------------------------------------------


def _pow2_ge(n: int) -> int:
    return 1 << max(0, int(math.ceil(math.log2(max(int(n), 1)))))


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def tile_teacher(
    q_THD: torch.Tensor,
    cmp_k_SD: torch.Tensor,
    topk_indices_TK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    softmax_scale: float,
    num_heads: int,
    compress_ratio: int,
    padding_mask_T: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused ``SparseIndexerLoss._teacher`` (returns fp32 ``[T, K]`` targets)."""
    T, H, D = q_THD.shape
    K = topk_indices_TK.size(1)
    if q_THD.shape[1] != num_heads:
        raise ValueError("teacher head count does not match the TP-sharded query.")
    if not (q_THD.is_cuda and _is_pow2(D) and K > 0):
        raise ValueError("tile_teacher requires CUDA and power-of-two head dim / K > 0")
    q_c = q_THD.contiguous()
    k_c = cmp_k_SD.contiguous()
    idx_c = topk_indices_TK.to(torch.int64).contiguous()
    lse_c = attn_lse_TH.contiguous()
    if cu_seqlens is not None:
        pool_start = _compressed_pool_start(cu_seqlens, compress_ratio, T)
    else:
        pool_start = torch.zeros(T, dtype=torch.int32, device=q_THD.device)
    p = torch.empty((T, K), dtype=torch.float32, device=q_THD.device)
    pad_ptr = padding_mask_T if padding_mask_T is not None else p
    if padding_mask_T is not None:
        padding_mask_T = padding_mask_T.contiguous()
        pad_ptr = padding_mask_T
    _teacher_kernel[(T,)](
        q_c,
        k_c,
        idx_c,
        pool_start,
        lse_c,
        pad_ptr,
        p,
        K,
        float(softmax_scale),
        H=H,
        D=D,
        BLOCK_K=_pow2_ge(K),
        HAS_PAD=padding_mask_T is not None,
        num_warps=4,
    )
    return p


def inner_scores_tile(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    weights: torch.Tensor,
    pool_start_L1: torch.Tensor,
    newest_L1: torch.Tensor,
    *,
    candidates_BLN: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused inner-indexer relaxed score ``scores_BLN`` (``-inf`` outside visibility)."""
    T, H, D = idx_q.shape
    N = idx_k.size(0)
    if not (idx_q.is_cuda and _is_pow2(D)):
        raise ValueError("inner_scores_tile requires CUDA and power-of-two head dim")
    out_dtype = idx_q.dtype
    q_c = idx_q.contiguous()
    k_c = idx_k.contiguous()
    w_c = weights.contiguous()
    pool = pool_start_L1.reshape(-1).contiguous()
    newest = newest_L1.reshape(-1).contiguous()
    out = torch.empty((T, N), dtype=out_dtype, device=idx_q.device)
    block_n = 64
    grid = (T, triton.cdiv(N, block_n))
    if candidates_BLN is not None:
        cand = candidates_BLN if candidates_BLN.is_contiguous() else candidates_BLN.contiguous()
        cand_arg = cand
    else:
        cand_arg = out
    _scores_kernel[grid](
        q_c,
        k_c,
        w_c,
        out,
        pool,
        newest,
        cand_arg,
        T,
        N,
        H=H,
        D=D,
        BLOCK_N=block_n,
        ROUND=(idx_q.dtype == torch.bfloat16 and weights.dtype == torch.bfloat16),
        HAS_CAND=candidates_BLN is not None,
        num_warps=4,
    )
    return out


class _StudentLogitsTile(torch.autograd.Function):
    @staticmethod
    def forward(ctx, idx_q, idx_k, weights, local_BLK, pool_start_L1):
        q = idx_q.contiguous()
        k = idx_k.contiguous()
        w = weights.contiguous()
        local = local_BLK.to(torch.int64).contiguous()
        pool = pool_start_L1.reshape(-1).contiguous()
        T, H, D = q.shape
        K = local.size(1)
        out = torch.empty((T, K), dtype=q.dtype, device=q.device)
        round_bf16 = q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
        _student_fwd_kernel[(T,)](
            q,
            k,
            w,
            local,
            pool,
            out,
            K,
            H=H,
            D=D,
            BLOCK_K=_pow2_ge(K),
            ROUND=round_bf16,
            num_warps=4,
        )
        needs = any(ctx.needs_input_grad[:3])
        if needs:
            ctx.save_for_backward(q, k, w, local, pool)
        ctx.round_bf16 = round_bf16
        ctx.needs = needs
        ctx.input_dtypes = (idx_q.dtype, idx_k.dtype, weights.dtype)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, w, local, pool = ctx.saved_tensors
        T, H, D = q.shape
        K = local.size(1)
        g = grad_out.contiguous()
        dq = torch.empty_like(q)
        dw = torch.empty_like(w)
        dk_fp32 = torch.zeros((k.size(0), D), dtype=torch.float32, device=k.device)
        _student_bwd_kernel[(T,)](
            q,
            k,
            w,
            local,
            pool,
            g,
            dq,
            dk_fp32,
            dw,
            K,
            H=H,
            D=D,
            BLOCK_K=_pow2_ge(K),
            ROUND=ctx.round_bf16,
            num_warps=4,
        )
        dk = dk_fp32.to(ctx.input_dtypes[1])
        return dq, dk, dw, None, None


def student_logits_tile(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    weights: torch.Tensor,
    local_BLK: torch.Tensor,
    pool_start_L1: torch.Tensor,
) -> torch.Tensor:
    """Fused differentiable student logits at the document-local picks."""
    return _StudentLogitsTile.apply(idx_q, idx_k, weights, local_BLK, pool_start_L1)


# ---------------------------------------------------------------------------
# Monkeypatches
# ---------------------------------------------------------------------------
_ORIG: dict = {}


def _install_teacher(loss_cls) -> None:
    original = loss_cls._teacher
    if getattr(original, "_tile_indexer", False):
        return
    _ORIG["teacher"] = original

    def _teacher(
        self,
        q_THD,
        cmp_k_SD,
        topk_indices_TK,
        attn_lse_TH,
        cu_seqlens,
        padding_mask_T=None,
    ):
        if not (q_THD.is_cuda and _is_pow2(q_THD.size(-1)) and topk_indices_TK.size(0) > 0):
            return original(self, q_THD, cmp_k_SD, topk_indices_TK, attn_lse_TH, cu_seqlens, padding_mask_T)
        p_TK = tile_teacher(
            q_THD,
            cmp_k_SD,
            topk_indices_TK,
            attn_lse_TH,
            cu_seqlens,
            softmax_scale=self.softmax_scale,
            num_heads=self.num_heads,
            compress_ratio=self.compress_ratio,
            padding_mask_T=padding_mask_T,
        )
        from torchtitan.distributed.spmd_types import spmd_mesh_group
        from torch.distributed._functional_collectives import all_reduce, wait_tensor

        tp_group = spmd_mesh_group("tp")
        if tp_group is not None:
            p_TK = wait_tensor(all_reduce(p_TK, "sum", tp_group))
        return p_TK

    _teacher._tile_indexer = True
    loss_cls._teacher = _teacher


def _install_inner(indexer_mod) -> None:
    inner_cls = indexer_mod.InnerIndexer
    original_forward = inner_cls.forward
    if getattr(original_forward, "_tile_indexer", False):
        return
    original_student = indexer_mod._student_logits
    _ORIG["inner_forward"] = original_forward
    _ORIG["student_logits"] = original_student

    def _student_logits_patch(idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, local_BLK, cu_seqlens, cu_seqlens_k):
        if not (idx_q_BLHiDi.is_cuda and _is_pow2(idx_q_BLHiDi.size(-1)) and local_BLK.size(1) > 0):
            return original_student(
                idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, local_BLK, cu_seqlens, cu_seqlens_k
            )
        pool_start_L1, _, _ = indexer_mod._document_intervals(
            cu_seqlens, cu_seqlens_k, num_tokens=idx_q_BLHiDi.size(0)
        )
        return student_logits_tile(
            idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, local_BLK, pool_start_L1
        )

    _student_logits_patch._tile_indexer = True
    indexer_mod._student_logits = _student_logits_patch

    def _forward(self, idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, attention_metadata, *, candidates_BL1C):
        num_cmp = idx_k_BNDi.size(0)
        if not (idx_q_BLHiDi.is_cuda and _is_pow2(idx_q_BLHiDi.size(-1)) and self.index_topk > 0 and num_cmp > 0):
            return original_forward(
                self, idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, attention_metadata, candidates_BL1C=candidates_BL1C
            )
        assert self.compress_ratio > 0, (
            "A selector reads its compressed pool's frame, which only a layer that pools "
            f"owns, so compress_ratio must be positive (got {self.compress_ratio})."
        )
        cu_seqlens = attention_metadata.cu_seq_q
        cu_seqlens_k = attention_metadata.cu_seq_k
        T = idx_q_BLHiDi.size(0)
        pool_start_L1, newest_L1, newest_valid_L1 = selection_params_tile(
            cu_seqlens, cu_seqlens_k, num_tokens=T, ratio=self.compress_ratio
        )
        with torch.no_grad():
            if self.mode is indexer_mod.REINDEX and self.has_candidate_pool:
                assert candidates_BL1C is not None, (
                    "A Reindex Mode indexer with candidate_topk_blocks set searches the "
                    "pool the candidate source built, which no preceding layer produced."
                )
                scores_BLN = inner_scores_tile(
                    idx_q_BLHiDi,
                    idx_k_BNDi,
                    weights_BLHi,
                    pool_start_L1,
                    newest_L1,
                    candidates_BLN=candidates_BL1C,
                )
            else:
                scores_BLN = inner_scores_tile(
                    idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, pool_start_L1, newest_L1
                )
            if self.mode is indexer_mod.FULL and self.has_candidate_pool:
                candidates_BL1C = self.select_candidate_blocks(
                    scores_BLN,
                    newest_L1,
                    newest_valid_L1,
                    self.candidate_topk_blocks,
                    self.candidate_block_size,
                )
            topk = min(self.index_topk, num_cmp)
            selection = scores_BLN.topk(topk, dim=-1, sorted=False)
            selected_BLK = selection.indices
            selected_valid_BLK = (selected_BLK >= pool_start_L1) & (selected_BLK <= newest_L1)
            local_BLK = torch.where(selected_valid_BLK, selected_BLK - pool_start_L1, -1)
            topk_indices_BLK = local_BLK.sort(dim=-1, descending=True).values

        topk_scores_BLK = student_logits_tile(
            idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, topk_indices_BLK, pool_start_L1
        )
        return topk_indices_BLK, topk_scores_BLK, candidates_BL1C

    _forward._tile_indexer = True
    inner_cls.forward = _forward


def install_v41_tile_indexer(*, tile_teacher: bool = True, tile_inner: bool = True) -> None:
    """Install the fused V4.1 indexer kernels as monkeypatches (idempotent)."""
    if tile_teacher:
        from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

        _install_teacher(SparseIndexerLoss)
    if tile_inner:
        from torchtitan_npu.models.deepseek_v4_1 import indexer as indexer_mod

        _install_inner(indexer_mod)


def uninstall_v41_tile_indexer() -> None:
    """Restore the reference methods (for tests / A-B benchmarking)."""
    if "teacher" in _ORIG:
        from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

        SparseIndexerLoss._teacher = _ORIG.pop("teacher")
    if "student_logits" in _ORIG or "inner_forward" in _ORIG:
        from torchtitan_npu.models.deepseek_v4_1 import indexer as indexer_mod

        if "student_logits" in _ORIG:
            indexer_mod._student_logits = _ORIG.pop("student_logits")
        if "inner_forward" in _ORIG:
            indexer_mod.InnerIndexer.forward = _ORIG.pop("inner_forward")

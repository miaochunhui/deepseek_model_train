"""SM120-optimized Triton kernels for Attention Gym's ``gather_attn``.

Eliminates the dominant bottlenecks of stock ``attn_gym`` on Blackwell SM120
workstation GPUs (e.g., 8x RTX PRO 4500) for DeepSeek-V4.1-Flash ``base40_v32k``
(B=1, H=4, S=8192, N=4096, D=64, TOPK=32, WINDOW=128, share_kv=True, bf16):

1. ``_gather_attn_bwd_dsparse_kv`` (stock 9.31 ms/step, 245 us/call):
   Stock pads a single sparse KV vector to 16 columns (93.75% zeros) for
   ``tl.dot``, reloads ``output`` 32x per query to recompute ``delta``, and
   runs 4 separate head CTAs plus a post-reduction kernel.
   We provide two 100% deterministic, zero-atomic SM120 paths:
   - **2-stage L2-resident Tensor-Core path** (``share_kv=True``, ``bf16``,
     ``H <= 16``, ``edge_dk <= 48 MiB < 64 MiB L2``):
     * Stage 1 (``_bwd_sparse_tc_packed`` / ``_bwd_sparse_tc_h16``): loads
       ``Q, O, dO, lse`` once per query, computes ``delta``, loads each
       query's ``TOPK`` sparse KV vectors once across all ``H`` heads, packs
       ``[Q; dO]`` into a single ``(16, D)`` BF16 Tensor-Core tile (3 HMMA
       ``tl.dot`` ops total for ``H <= 8``, zero register spills, 1 warp/CTA),
       and emits both ``dQ_sparse`` and per-edge ``edge_dk`` into L2.
     * Stage 2 (``_edge_dk_reduce_adaptive`` + ``_reduce_hot_only``):
       deterministic CSR reduction over ``edge_dk`` (32.5 MB L2 read vs 268 MB
       for direct CSR), with adaptive split-K only for skewed hot tokens
       (``count > SPLIT_THRESH``) so cold tokens write directly without
       touching the partial buffer.
   - **Standalone / general vectorized CSR FP32-FMA path**
     (``_dsparse_csr_fma_adaptive``, also exported as
     ``gather_attn_bwd_dsparse_kv_sm120``): direct 1-warp (zero ``bar.sync``,
     zero SMEM) 128-bit vectorized FP32 FMA with deferred ``axis=0`` reduction
     and adaptive split-K, supporting arbitrary ``H``, ``share_kv=False``, and
     ``fp16``/``fp32`` dtypes without zero-padded ``tl.dot``.

2. ``_gather_attn_bwd_dq`` (stock 5.68 ms/step) & ``_gather_attn_bwd_dlocal_kv``:
   Splits out the 4x-redundant sparse loop into Stage 1, replaces local-window
   ``bwd_dq`` with a TMA + ``exp2`` kernel reusing precomputed ``delta``,
   drops redundant ``output`` TMA loads from ``dlocal_kv``, and replaces the
   strided PyTorch head-sum with a vectorized Triton ``_sum_heads_bhsd`` kernel.

3. ``_gather_attn_fwd`` (stock 5.12 ms/step) & ``_build_index_query_map``
   (stock 3.49 ms/step):
   Replaces the 4x-redundant sparse forward loop with a Tensor-Core sparse
   forward kernel merged algebraically into TMA + ``exp2`` local forward, and
   uses ``int16`` (``N <= 32766``) / ``int32`` radix-sort keys while storing
   ``sorted_entries`` directly in ``selected_queries`` (same shape/dtype).

Integration API::

    from recipes.v41_attn_sm120 import install_v41_attn_sm120
    install_v41_attn_sm120()
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from attn_gym._backends.triton.utils import (
    can_use_tma,
    ptr_offset,
    requires_int64_offsets,
)
from attn_gym.sparse.gather_attn.impl.triton.primitives import (
    can_use_shared_kv_schedule,
    causal_window_mask,
    load_document_bounds,
    offset_strides,
)

__all__ = [
    "install_v41_attn_sm120",
    "uninstall_v41_attn_sm120",
    "build_index_query_map_sm120",
    "launch_forward_sm120",
    "launch_backward_sm120",
    "gather_attn_bwd_dsparse_kv_sm120",
]

_LOG2_E = tl.constexpr(math.log2(math.e))
_L2_EDGE_DK_MAX_BYTES = 48 * 1024 * 1024  # keep edge_dk resident in 64 MiB L2
_SPLIT_M = 4
_SPLIT_THRESH = 64


# ---------------------------------------------------------------------------
# Index map (int16/int32 sort keys, outputs sorted_entries directly)
# ---------------------------------------------------------------------------


@triton.jit
def _index_query_map_keys_sm120(
    kv_indices_ptr,
    sort_keys_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    num_documents,
    stride_b,
    stride_s,
    stride_k,
    S,
    SPARSE_SEQ_LEN,
    TOPK: tl.constexpr,
    HAS_CU: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Emit clamped document-global sort keys (-1 for invalid/out-of-pool)."""
    strides = offset_strides((stride_b, stride_s, stride_k), WIDE)
    row = tl.program_id(0)
    tile = tl.program_id(1)
    if WIDE:
        row = row.to(tl.int64)
        tile = tile.to(tl.int64)
    batch = row // S
    query_position = row % S
    slots = tile * BLOCK_K + tl.arange(0, BLOCK_K)
    slot_mask = slots < TOPK

    candidate_start = 0
    candidate_end = SPARSE_SEQ_LEN
    if HAS_CU:
        _, _, candidate_start, candidate_end = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, query_position, num_documents, S, WIDE
        )
    indices = tl.load(
        kv_indices_ptr + ptr_offset((batch, query_position, slots), strides),
        mask=slot_mask,
        other=-1,
    )
    valid = (indices >= 0) & (indices < candidate_end - candidate_start)
    global_idx = tl.where(valid, indices, 0) + candidate_start
    tl.store(
        sort_keys_ptr + row * TOPK + slots,
        tl.where(valid, global_idx, -1),
        mask=slot_mask,
    )


def build_index_query_map_sm120(
    kv_indices: torch.Tensor,
    sparse_seq_len: int,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert query-major selections into CSR ``(sorted_entries, block_offsets)``.

    Stores ``sorted_entries`` (``q * topk + slot`` as ``int32``) in the first
    output tensor (identical shape/dtype to stock ``selected_queries``) so the
    2-stage backward indexes ``edge_dk`` directly while direct-CSR recovers
    ``q = entry // topk`` in one shift.
    """
    batch, seq_len, topk = kv_indices.shape
    if seq_len == 0 or topk == 0 or sparse_seq_len == 0:
        return (
            torch.empty(batch, 0, device=kv_indices.device, dtype=torch.int32),
            torch.zeros(batch, sparse_seq_len + 1, device=kv_indices.device, dtype=torch.int32),
        )

    if sparse_seq_len <= 32766:
        key_dtype = torch.int16
    elif sparse_seq_len <= (1 << 31) - 2:
        key_dtype = torch.int32
    else:
        key_dtype = torch.int64

    sort_keys = torch.empty((batch, seq_len * topk), device=kv_indices.device, dtype=key_dtype)
    has_cu = cu_seqlens is not None
    num_documents = cu_seqlens.numel() - 1 if has_cu else 0
    wide = requires_int64_offsets(kv_indices, sort_keys, cu_seqlens, cu_seqlens_k)
    _index_query_map_keys_sm120[(batch * seq_len, triton.cdiv(topk, 256))](
        kv_indices,
        sort_keys,
        cu_seqlens if has_cu else sort_keys,
        cu_seqlens_k if has_cu else sort_keys,
        num_documents,
        *kv_indices.stride(),
        S=seq_len,
        SPARSE_SEQ_LEN=sparse_seq_len,
        TOPK=topk,
        HAS_CU=has_cu,
        WIDE=wide,
        BLOCK_K=256,
        num_warps=4,
    )
    sorted_indices, sorted_entries = torch.sort(sort_keys, dim=-1)
    block_ids = (
        torch.arange(sparse_seq_len + 1, device=kv_indices.device, dtype=key_dtype)
        .unsqueeze(0)
        .expand(batch, -1)
        .contiguous()
    )
    block_offsets = torch.searchsorted(sorted_indices, block_ids).to(torch.int32)
    return sorted_entries.to(torch.int32).contiguous(), block_offsets.contiguous()


# ---------------------------------------------------------------------------
# Forward kernels: Tensor-Core shared-KV sparse + TMA exp2 local window
# ---------------------------------------------------------------------------


@triton.jit
def _fwd_sparse_tc_kernel(
    query_ptr,
    sparse_kv_ptr,
    kv_indices_ptr,
    cu_q_ptr,
    cu_k_ptr,
    attention_sink_ptr,
    output_ptr,
    lse_ptr,
    Q_SB,
    Q_SH,
    Q_SS,
    SK_SB,
    SK_SS,
    KI_SB,
    KI_SS,
    L_SB,
    L_SH,
    num_documents,
    H: tl.constexpr,
    S,
    N,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Shared-KV sparse forward using 16-row Tensor-Core tiles across heads."""
    qpos = tl.program_id(0)
    batch = tl.program_id(1)
    offs_h = tl.arange(0, 16)
    offs_d = tl.arange(0, BLOCK_D)
    offs_k_base = tl.arange(0, BLOCK_K)
    h_mask = offs_h < H
    d_mask = offs_d < D
    hd_mask = h_mask[:, None] if EVEN_D else (h_mask[:, None] & d_mask[None, :])

    if EVEN_D:
        tl.multiple_of(Q_SS, 8)
        tl.multiple_of(Q_SH, 8)
        tl.multiple_of(SK_SS, 8)

    c_start = 0
    c_end = N
    if HAS_CU:
        _, _, c_start, c_end = load_document_bounds(
            cu_q_ptr, cu_k_ptr, qpos, num_documents, S, False
        )
    pool_len = c_end - c_start

    row_base = batch * Q_SB + offs_h[:, None] * Q_SH + qpos * Q_SS + offs_d[None, :]
    q = tl.load(query_ptr + row_base, mask=hd_mask, other=0.0)
    sink = tl.load(attention_sink_ptr + offs_h, mask=h_mask, other=-float("inf")).to(tl.float32)

    running_max = sink
    running_sum = tl.full((16,), 1.0, tl.float32)
    acc = tl.zeros((16, BLOCK_D), tl.float32)

    ki_base = batch * KI_SB + qpos * KI_SS
    sk_base = batch * SK_SB

    for k_start in tl.static_range(0, TOPK, BLOCK_K):
        offs_k = k_start + offs_k_base
        k_mask = offs_k < TOPK
        idx = tl.load(kv_indices_ptr + ki_base + offs_k, mask=k_mask, other=-1)
        valid = k_mask & (idx >= 0) & (idx < pool_len)
        gidx = tl.where(valid, idx, 0) + c_start
        ks_mask = valid[:, None] if EVEN_D else (valid[:, None] & d_mask[None, :])
        ks = tl.load(
            sparse_kv_ptr + sk_base + gidx[:, None] * SK_SS + offs_d[None, :],
            mask=ks_mask,
            other=0.0,
        )
        logits = tl.dot(q, tl.trans(ks)) * SCALE
        logits = tl.where(h_mask[:, None] & valid[None, :], logits, -float("inf"))
        tile_max = tl.max(logits, axis=1)
        new_max = tl.maximum(running_max, tile_max)
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.math.exp2((running_max - safe_max) * _LOG2_E)
        probs = tl.math.exp2((logits - safe_max[:, None]) * _LOG2_E)
        acc = acc * alpha[:, None]
        acc = tl.dot(probs.to(ks.dtype), ks, acc=acc)
        running_sum = running_sum * alpha + tl.sum(probs, axis=1)
        running_max = new_max

    out = acc / tl.where(running_sum > 0.0, running_sum, 1.0)[:, None]
    lse = running_max + tl.log(running_sum)
    tl.store(output_ptr + row_base, out, mask=hd_mask)
    tl.store(lse_ptr + batch * L_SB + offs_h * L_SH + qpos, lse, mask=h_mask)


@triton.jit
def _fwd_local_tma_exp2_kernel(
    q_desc,
    lk_desc,
    out_desc,
    cu_q_ptr,
    cu_k_ptr,
    attention_sink_ptr,
    lse_ptr,
    L_SB,
    L_SH,
    num_documents,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU: tl.constexpr,
    HAS_SPARSE: tl.constexpr,
    NUM_LOCAL_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Local sliding-window TMA forward merging exact sparse online-softmax state."""
    query_block = tl.program_id(0)
    bh = tl.program_id(1)
    head = bh % H
    batch = bh // H
    q_start_pos = query_block * BLOCK_M
    offs_m = q_start_pos + tl.arange(0, BLOCK_M)
    q_mask = offs_m < S

    q = tl.reshape(q_desc.load([batch, head, q_start_pos, 0]), (BLOCK_M, BLOCK_D))
    lse_ptrs = lse_ptr + batch * L_SB + head * L_SH + offs_m

    if HAS_SPARSE:
        running_max = tl.load(lse_ptrs, mask=q_mask, other=-float("inf"))
        acc = tl.reshape(out_desc.load([batch, head, q_start_pos, 0]), (BLOCK_M, BLOCK_D)).to(
            tl.float32
        )
        running_sum = tl.full((BLOCK_M,), 1.0, tl.float32)
    else:
        sink = tl.load(attention_sink_ptr + head).to(tl.float32)
        running_max = tl.full((BLOCK_M,), sink, tl.float32)
        running_sum = tl.full((BLOCK_M,), 1.0, tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    query_start = tl.zeros((BLOCK_M,), tl.int32)
    if HAS_CU:
        query_start, _, _, _ = load_document_bounds(
            cu_q_ptr, cu_k_ptr, offs_m, num_documents, S, False
        )

    first_local = q_start_pos - WINDOW + 1
    offs_n_base = tl.arange(0, BLOCK_N)
    for local_tile in tl.static_range(0, NUM_LOCAL_TILES):
        local_start = first_local + local_tile * BLOCK_N
        offs_n = local_start + offs_n_base
        local_mask = (offs_n >= 0) & (offs_n < S)
        lk = tl.reshape(lk_desc.load([batch, head, local_start, 0]), (BLOCK_N, BLOCK_D))
        logits = tl.dot(q, tl.trans(lk)) * SCALE
        valid = causal_window_mask(offs_m, offs_n, q_mask, local_mask, WINDOW)
        if HAS_CU:
            valid &= offs_n[None, :] >= query_start[:, None]
        logits = tl.where(valid, logits, -float("inf"))

        tile_max = tl.max(logits, axis=1)
        new_max = tl.maximum(running_max, tile_max)
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.math.exp2((running_max - safe_max) * _LOG2_E)
        probs = tl.math.exp2((logits - safe_max[:, None]) * _LOG2_E)
        acc = acc * alpha[:, None]
        acc = tl.dot(probs.to(lk.dtype), lk, acc=acc)
        running_sum = running_sum * alpha + tl.sum(probs, axis=1)
        running_max = new_max

    out = acc / tl.where(running_sum > 0.0, running_sum, 1.0)[:, None]
    out_desc.store(
        [batch, head, q_start_pos, 0],
        tl.reshape(out.to(q.dtype), (1, 1, BLOCK_M, BLOCK_D)),
    )
    tl.store(lse_ptrs, running_max + tl.log(running_sum), mask=q_mask)


# ---------------------------------------------------------------------------
# Backward Stage 1: Fused Tensor-Core Sparse dQ + edge_dk + delta (share_kv)
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_sparse_tc_packed_kernel(
    query_ptr,
    sparse_kv_ptr,
    kv_indices_ptr,
    cu_q_ptr,
    cu_k_ptr,
    output_ptr,
    grad_output_ptr,
    lse_ptr,
    dq_sparse_ptr,
    edge_dk_ptr,
    delta_ptr,
    Q_SB,
    Q_SH,
    Q_SS,
    SK_SB,
    SK_SS,
    KI_SB,
    KI_SS,
    L_SB,
    L_SH,
    D_SB,
    D_SH,
    EDK_SB,
    EDK_SS,
    EDK_SK,
    num_documents,
    H: tl.constexpr,
    S,
    N,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Packed Tensor-Core sparse backward for H <= 8, share_kv=True, bf16.

    Packs ``[Q; dO]`` into one ``(16, D)`` tile so scores+grad_probs share one
    ``tl.dot`` and ``probs^T @ dO + gs^T @ Q`` share one ``tl.dot`` (3 dots total).
    """
    qpos = tl.program_id(0)
    batch = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    offs_8 = tl.arange(0, 8)
    offs_k_base = tl.arange(0, BLOCK_K)
    h_mask = offs_8 < H
    d_mask = offs_d < D
    hd_mask = h_mask[:, None] if EVEN_D else (h_mask[:, None] & d_mask[None, :])

    if EVEN_D:
        tl.multiple_of(Q_SS, 8)
        tl.multiple_of(Q_SH, 8)
        tl.multiple_of(SK_SS, 8)
        tl.multiple_of(EDK_SK, 8)

    c_start = 0
    c_end = N
    if HAS_CU:
        _, _, c_start, c_end = load_document_bounds(
            cu_q_ptr, cu_k_ptr, qpos, num_documents, S, False
        )
    pool_len = c_end - c_start

    row_base = batch * Q_SB + offs_8[:, None] * Q_SH + qpos * Q_SS + offs_d[None, :]
    q8 = tl.load(query_ptr + row_base, mask=hd_mask, other=0.0)
    o8 = tl.load(output_ptr + row_base, mask=hd_mask, other=0.0, eviction_policy="evict_first")
    go8 = tl.load(grad_output_ptr + row_base, mask=hd_mask, other=0.0)
    lse8 = tl.load(lse_ptr + batch * L_SB + offs_8 * L_SH + qpos, mask=h_mask, other=0.0) * _LOG2_E
    delta8 = tl.sum(go8.to(tl.float32) * o8.to(tl.float32), axis=1)
    tl.store(delta_ptr + batch * D_SB + offs_8 * D_SH + qpos, delta8, mask=h_mask)

    q_go = tl.cat(q8, go8, can_reorder=False)
    go_q = tl.cat(go8, q8, can_reorder=False)

    dq = tl.zeros((16, BLOCK_D), tl.float32)
    ki_base = batch * KI_SB + qpos * KI_SS
    edk_base = batch * EDK_SB + qpos * EDK_SS
    sk_base = batch * SK_SB
    sc_l2 = SCALE * _LOG2_E
    zeros8 = tl.zeros((8, BLOCK_K), tl.bfloat16)

    for k_start in tl.static_range(0, TOPK, BLOCK_K):
        offs_k = k_start + offs_k_base
        k_mask = offs_k < TOPK
        idx = tl.load(kv_indices_ptr + ki_base + offs_k, mask=k_mask, other=-1)
        valid = k_mask & (idx >= 0) & (idx < pool_len)
        gidx = tl.where(valid, idx, 0) + c_start
        ks_mask = valid[:, None] if EVEN_D else (valid[:, None] & d_mask[None, :])
        ks = tl.load(
            sparse_kv_ptr + sk_base + gidx[:, None] * SK_SS + offs_d[None, :],
            mask=ks_mask,
            other=0.0,
        )

        sgp = tl.dot(q_go, tl.trans(ks))
        scores8, gp8 = tl.split(tl.permute(tl.reshape(sgp, (2, 8, BLOCK_K)), (1, 2, 0)))

        probs8 = tl.where(
            h_mask[:, None] & valid[None, :],
            tl.math.exp2(scores8 * sc_l2 - lse8[:, None]),
            0.0,
        )
        gs8 = probs8 * (gp8 - delta8[:, None]) * SCALE

        w16 = tl.cat(probs8.to(ks.dtype), gs8.to(ks.dtype), can_reorder=False)
        dk = tl.dot(tl.trans(w16), go_q)

        gs16 = tl.cat(gs8.to(ks.dtype), zeros8, can_reorder=False)
        dq = tl.dot(gs16, ks, acc=dq)

        tl.store(
            edge_dk_ptr + edk_base + offs_k[:, None] * EDK_SK + offs_d[None, :],
            dk,
            mask=ks_mask,
        )

    dq8, _ = tl.split(tl.permute(tl.reshape(dq, (2, 8, BLOCK_D)), (1, 2, 0)))
    tl.store(dq_sparse_ptr + row_base, dq8, mask=hd_mask)


@triton.jit
def _bwd_sparse_tc_h16_kernel(
    query_ptr,
    sparse_kv_ptr,
    kv_indices_ptr,
    cu_q_ptr,
    cu_k_ptr,
    output_ptr,
    grad_output_ptr,
    lse_ptr,
    dq_sparse_ptr,
    edge_dk_ptr,
    delta_ptr,
    Q_SB,
    Q_SH,
    Q_SS,
    SK_SB,
    SK_SS,
    KI_SB,
    KI_SS,
    L_SB,
    L_SH,
    D_SB,
    D_SH,
    EDK_SB,
    EDK_SS,
    EDK_SK,
    num_documents,
    H: tl.constexpr,
    S,
    N,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Tensor-Core sparse backward for 9 <= H <= 16, share_kv=True, bf16."""
    qpos = tl.program_id(0)
    batch = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    offs_h = tl.arange(0, 16)
    offs_k_base = tl.arange(0, BLOCK_K)
    h_mask = offs_h < H
    d_mask = offs_d < D
    hd_mask = h_mask[:, None] if EVEN_D else (h_mask[:, None] & d_mask[None, :])

    if EVEN_D:
        tl.multiple_of(Q_SS, 8)
        tl.multiple_of(Q_SH, 8)
        tl.multiple_of(SK_SS, 8)
        tl.multiple_of(EDK_SK, 8)

    c_start = 0
    c_end = N
    if HAS_CU:
        _, _, c_start, c_end = load_document_bounds(
            cu_q_ptr, cu_k_ptr, qpos, num_documents, S, False
        )
    pool_len = c_end - c_start

    row_base = batch * Q_SB + offs_h[:, None] * Q_SH + qpos * Q_SS + offs_d[None, :]
    q = tl.load(query_ptr + row_base, mask=hd_mask, other=0.0)
    o = tl.load(output_ptr + row_base, mask=hd_mask, other=0.0, eviction_policy="evict_first")
    go = tl.load(grad_output_ptr + row_base, mask=hd_mask, other=0.0)
    lse = tl.load(lse_ptr + batch * L_SB + offs_h * L_SH + qpos, mask=h_mask, other=0.0) * _LOG2_E
    delta = tl.sum(go.to(tl.float32) * o.to(tl.float32), axis=1)
    tl.store(delta_ptr + batch * D_SB + offs_h * D_SH + qpos, delta, mask=h_mask)

    dq = tl.zeros((16, BLOCK_D), tl.float32)
    ki_base = batch * KI_SB + qpos * KI_SS
    edk_base = batch * EDK_SB + qpos * EDK_SS
    sk_base = batch * SK_SB
    sc_l2 = SCALE * _LOG2_E

    for k_start in tl.static_range(0, TOPK, BLOCK_K):
        offs_k = k_start + offs_k_base
        k_mask = offs_k < TOPK
        idx = tl.load(kv_indices_ptr + ki_base + offs_k, mask=k_mask, other=-1)
        valid = k_mask & (idx >= 0) & (idx < pool_len)
        gidx = tl.where(valid, idx, 0) + c_start
        ks_mask = valid[:, None] if EVEN_D else (valid[:, None] & d_mask[None, :])
        ks = tl.load(
            sparse_kv_ptr + sk_base + gidx[:, None] * SK_SS + offs_d[None, :],
            mask=ks_mask,
            other=0.0,
        )

        scores = tl.dot(q, tl.trans(ks)) * sc_l2
        probs = tl.where(
            h_mask[:, None] & valid[None, :], tl.math.exp2(scores - lse[:, None]), 0.0
        )
        gp = tl.dot(go, tl.trans(ks))
        gs_scaled = probs * (gp - delta[:, None]) * SCALE
        dq = tl.dot(gs_scaled.to(ks.dtype), ks, acc=dq)

        dk = tl.dot(tl.trans(probs.to(ks.dtype)), go)
        dk = tl.dot(tl.trans(gs_scaled.to(ks.dtype)), q, acc=dk)
        tl.store(
            edge_dk_ptr + edk_base + offs_k[:, None] * EDK_SK + offs_d[None, :],
            dk,
            mask=ks_mask,
        )

    tl.store(dq_sparse_ptr + row_base, dq, mask=hd_mask)


# ---------------------------------------------------------------------------
# Backward Stage 2: Deterministic Adaptive Split-K CSR Edge Reduce
# ---------------------------------------------------------------------------


@triton.jit
def _edge_dk_reduce_adaptive_kernel(
    edge_dk_ptr,
    sorted_entries_ptr,
    block_offsets_ptr,
    partial_ptr,
    grad_sparse_kv_ptr,
    EDK_SB,
    EDK_SE,
    SE_SB,
    BO_SB,
    GSK_SB,
    GSK_SS,
    N,
    D: tl.constexpr,
    SPLIT_M: tl.constexpr,
    SPLIT_THRESH: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Deterministic CSR sum over L2-resident ``edge_dk`` with adaptive split-K."""
    sparse_index = tl.program_id(0)
    bs = tl.program_id(1)
    split_id = bs % SPLIT_M
    batch = bs // SPLIT_M

    entry_start = tl.load(block_offsets_ptr + batch * BO_SB + sparse_index)
    entry_end = tl.load(block_offsets_ptr + batch * BO_SB + sparse_index + 1)
    total = entry_end - entry_start

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    if EVEN_D:
        tl.multiple_of(EDK_SE, 8)
    edk_base = batch * EDK_SB
    se_base = batch * SE_SB
    offs_m = tl.arange(0, BLOCK_M)

    if total <= SPLIT_THRESH:
        if split_id != 0:
            return
        out_ptr = grad_sparse_kv_ptr + batch * GSK_SB + sparse_index * GSK_SS + offs_d
        if total <= 0:
            if EVEN_D:
                tl.store(out_ptr, tl.zeros((BLOCK_D,), tl.float32))
            else:
                tl.store(out_ptr, tl.zeros((BLOCK_D,), tl.float32), mask=d_mask)
            return
        acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        for tile in tl.range(entry_start, entry_end, BLOCK_M):
            e_offs = tile + offs_m
            e_mask = e_offs < entry_end
            e_idx = tl.load(sorted_entries_ptr + se_base + e_offs, mask=e_mask, other=0)
            v_mask = e_mask[:, None] if EVEN_D else (e_mask[:, None] & d_mask[None, :])
            v = tl.load(
                edge_dk_ptr + edk_base + e_idx[:, None] * EDK_SE + offs_d[None, :],
                mask=v_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc += v
        res = tl.sum(acc, axis=0)
        if EVEN_D:
            tl.store(out_ptr, res)
        else:
            tl.store(out_ptr, res, mask=d_mask)
        return

    n_tiles = tl.cdiv(total, BLOCK_M)
    tiles_per_split = tl.cdiv(n_tiles, SPLIT_M)
    my_start = entry_start + split_id * tiles_per_split * BLOCK_M
    my_end = tl.minimum(entry_end, my_start + tiles_per_split * BLOCK_M)
    p_ptr = partial_ptr + ((batch * N + sparse_index) * SPLIT_M + split_id) * BLOCK_D + offs_d
    if my_start >= my_end:
        tl.store(p_ptr, tl.zeros((BLOCK_D,), tl.float32))
        return
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    for tile in tl.range(my_start, my_end, BLOCK_M):
        e_offs = tile + offs_m
        e_mask = e_offs < my_end
        e_idx = tl.load(sorted_entries_ptr + se_base + e_offs, mask=e_mask, other=0)
        v_mask = e_mask[:, None] if EVEN_D else (e_mask[:, None] & d_mask[None, :])
        v = tl.load(
            edge_dk_ptr + edk_base + e_idx[:, None] * EDK_SE + offs_d[None, :],
            mask=v_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc += v
    tl.store(p_ptr, tl.sum(acc, axis=0))


@triton.jit
def _reduce_hot_only_kernel(
    partial_ptr,
    block_offsets_ptr,
    out_ptr,
    BO_SB,
    GSK_SB,
    GSK_SS,
    N,
    D: tl.constexpr,
    SPLIT_M: tl.constexpr,
    SPLIT_THRESH: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Deterministically sum split-K partials only for hot tokens."""
    sparse_index = tl.program_id(0)
    batch = tl.program_id(1)
    entry_start = tl.load(block_offsets_ptr + batch * BO_SB + sparse_index)
    entry_end = tl.load(block_offsets_ptr + batch * BO_SB + sparse_index + 1)
    if entry_end - entry_start <= SPLIT_THRESH:
        return
    offs_d = tl.arange(0, BLOCK_D)
    acc = tl.zeros((BLOCK_D,), tl.float32)
    base = (batch * N + sparse_index) * SPLIT_M * BLOCK_D
    for s in tl.static_range(SPLIT_M):
        acc += tl.load(partial_ptr + base + s * BLOCK_D + offs_d)
    out_p = out_ptr + batch * GSK_SB + sparse_index * GSK_SS + offs_d
    if EVEN_D:
        tl.store(out_p, acc)
    else:
        tl.store(out_p, acc, mask=offs_d < D)


# ---------------------------------------------------------------------------
# General / Standalone Direct Vectorized FP32-FMA CSR dsparse_kv (no zero-pad)
# ---------------------------------------------------------------------------


@triton.jit
def _compute_delta_kernel(
    output_ptr,
    grad_output_ptr,
    delta_ptr,
    O_SB,
    O_SH,
    O_SS,
    D_SB,
    D_SH,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    head = bh % H
    batch = bh // H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < S
    d_mask = offs_d < D
    mask = m_mask[:, None] if EVEN_D else (m_mask[:, None] & d_mask[None, :])
    if EVEN_D:
        tl.multiple_of(O_SS, 8)
    base = batch * O_SB + head * O_SH + offs_m[:, None] * O_SS + offs_d[None, :]
    o = tl.load(output_ptr + base, mask=mask, other=0.0).to(tl.float32)
    go = tl.load(grad_output_ptr + base, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        delta_ptr + batch * D_SB + head * D_SH + offs_m,
        tl.sum(o * go, axis=1),
        mask=m_mask,
    )


@triton.jit
def _dsparse_csr_fma_adaptive_kernel(
    query_ptr,
    sparse_kv_ptr,
    entries_ptr,
    block_offsets_ptr,
    grad_output_ptr,
    lse_ptr,
    delta_ptr,
    partial_ptr,
    grad_sparse_kv_ptr,
    Q_SB,
    Q_SH,
    Q_SS,
    SK_SB,
    SK_SH,
    SK_SS,
    SQ_SB,
    BO_SB,
    L_SB,
    L_SH,
    D_SB,
    D_SH,
    GSK_SB,
    GSK_SH,
    GSK_SS,
    H: tl.constexpr,
    S,
    N,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    ENTRIES_ARE_FLAT: tl.constexpr,
    SPLIT_M: tl.constexpr,
    SPLIT_THRESH: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """1-warp vectorized FP32-FMA CSR ``dsparse_kv`` with adaptive split-K.

    Zero 15/16-padded ``tl.dot``, zero ``bar.sync``, zero SMEM, deferred
    ``axis=0`` reduction. Works for arbitrary ``H``, ``share_kv=False``, and
    ``bf16``/``fp16``/``fp32``.
    """
    sparse_index = tl.program_id(0)
    bhs = tl.program_id(1)
    split_id = bhs % SPLIT_M
    bh = bhs // SPLIT_M
    head = bh % H
    batch = bh // H

    entry_start = tl.load(block_offsets_ptr + batch * BO_SB + sparse_index)
    entry_end = tl.load(block_offsets_ptr + batch * BO_SB + sparse_index + 1)
    total = entry_end - entry_start

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    offs_m = tl.arange(0, BLOCK_M)
    q_base = batch * Q_SB + head * Q_SH
    l_base = batch * L_SB + head * L_SH
    d_base = batch * D_SB + head * D_SH
    sq_base = batch * SQ_SB
    sc_l2 = SCALE * _LOG2_E
    if EVEN_D:
        tl.multiple_of(Q_SS, 8)
        tl.multiple_of(Q_SH, 8)

    if total <= SPLIT_THRESH:
        if split_id != 0:
            return
        out_ptr = (
            grad_sparse_kv_ptr
            + batch * GSK_SB
            + head * GSK_SH
            + sparse_index * GSK_SS
            + offs_d
        )
        if total <= 0:
            if EVEN_D:
                tl.store(out_ptr, tl.zeros((BLOCK_D,), tl.float32))
            else:
                tl.store(out_ptr, tl.zeros((BLOCK_D,), tl.float32), mask=d_mask)
            return
        sv_p = (
            sparse_kv_ptr + batch * SK_SB + head * SK_SH + sparse_index * SK_SS + offs_d
        )
        sv = tl.load(sv_p).to(tl.float32) if EVEN_D else tl.load(sv_p, mask=d_mask, other=0.0).to(tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        for tile in tl.range(entry_start, entry_end, BLOCK_M):
            e_offs = tile + offs_m
            e_mask = e_offs < entry_end
            raw = tl.load(entries_ptr + sq_base + e_offs, mask=e_mask, other=0)
            qpos = raw // TOPK if ENTRIES_ARE_FLAT else raw
            q_mask = e_mask & (qpos >= 0) & (qpos < S)
            mat_mask = q_mask[:, None] if EVEN_D else (q_mask[:, None] & d_mask[None, :])
            q_off = q_base + qpos[:, None] * Q_SS + offs_d[None, :]
            q = tl.load(query_ptr + q_off, mask=mat_mask, other=0.0).to(tl.float32)
            go = tl.load(grad_output_ptr + q_off, mask=mat_mask, other=0.0).to(tl.float32)
            lse = tl.load(lse_ptr + l_base + qpos, mask=q_mask, other=0.0) * _LOG2_E
            delta = tl.load(delta_ptr + d_base + qpos, mask=q_mask, other=0.0)
            scores = tl.sum(q * sv[None, :], axis=1) * sc_l2
            gp = tl.sum(go * sv[None, :], axis=1)
            probs = tl.where(q_mask, tl.math.exp2(scores - lse), 0.0)
            gs_scaled = probs * (gp - delta) * SCALE
            acc += probs[:, None] * go + gs_scaled[:, None] * q
        res = tl.sum(acc, axis=0)
        if EVEN_D:
            tl.store(out_ptr, res)
        else:
            tl.store(out_ptr, res, mask=d_mask)
        return

    n_tiles = tl.cdiv(total, BLOCK_M)
    tiles_per_split = tl.cdiv(n_tiles, SPLIT_M)
    my_start = entry_start + split_id * tiles_per_split * BLOCK_M
    my_end = tl.minimum(entry_end, my_start + tiles_per_split * BLOCK_M)
    p_ptr = (
        partial_ptr
        + (((batch * H + head) * N + sparse_index) * SPLIT_M + split_id) * BLOCK_D
        + offs_d
    )
    if my_start >= my_end:
        tl.store(p_ptr, tl.zeros((BLOCK_D,), tl.float32))
        return
    sv_p = sparse_kv_ptr + batch * SK_SB + head * SK_SH + sparse_index * SK_SS + offs_d
    sv = tl.load(sv_p).to(tl.float32) if EVEN_D else tl.load(sv_p, mask=d_mask, other=0.0).to(tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    for tile in tl.range(my_start, my_end, BLOCK_M):
        e_offs = tile + offs_m
        e_mask = e_offs < my_end
        raw = tl.load(entries_ptr + sq_base + e_offs, mask=e_mask, other=0)
        qpos = raw // TOPK if ENTRIES_ARE_FLAT else raw
        q_mask = e_mask & (qpos >= 0) & (qpos < S)
        mat_mask = q_mask[:, None] if EVEN_D else (q_mask[:, None] & d_mask[None, :])
        q_off = q_base + qpos[:, None] * Q_SS + offs_d[None, :]
        q = tl.load(query_ptr + q_off, mask=mat_mask, other=0.0).to(tl.float32)
        go = tl.load(grad_output_ptr + q_off, mask=mat_mask, other=0.0).to(tl.float32)
        lse = tl.load(lse_ptr + l_base + qpos, mask=q_mask, other=0.0) * _LOG2_E
        delta = tl.load(delta_ptr + d_base + qpos, mask=q_mask, other=0.0)
        scores = tl.sum(q * sv[None, :], axis=1) * sc_l2
        gp = tl.sum(go * sv[None, :], axis=1)
        probs = tl.where(q_mask, tl.math.exp2(scores - lse), 0.0)
        gs_scaled = probs * (gp - delta) * SCALE
        acc += probs[:, None] * go + gs_scaled[:, None] * q
    tl.store(p_ptr, tl.sum(acc, axis=0))


@triton.jit
def _reduce_csr_hot_per_head_kernel(
    partial_ptr,
    block_offsets_ptr,
    out_ptr,
    BO_SB,
    GSK_SB,
    GSK_SH,
    GSK_SS,
    H: tl.constexpr,
    N,
    D: tl.constexpr,
    SPLIT_M: tl.constexpr,
    SPLIT_THRESH: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    sparse_index = tl.program_id(0)
    bh = tl.program_id(1)
    head = bh % H
    batch = bh // H
    entry_start = tl.load(block_offsets_ptr + batch * BO_SB + sparse_index)
    entry_end = tl.load(block_offsets_ptr + batch * BO_SB + sparse_index + 1)
    if entry_end - entry_start <= SPLIT_THRESH:
        return
    offs_d = tl.arange(0, BLOCK_D)
    acc = tl.zeros((BLOCK_D,), tl.float32)
    base = ((batch * H + head) * N + sparse_index) * SPLIT_M * BLOCK_D
    for s in tl.static_range(SPLIT_M):
        acc += tl.load(partial_ptr + base + s * BLOCK_D + offs_d)
    out_p = out_ptr + batch * GSK_SB + head * GSK_SH + sparse_index * GSK_SS + offs_d
    if EVEN_D:
        tl.store(out_p, acc)
    else:
        tl.store(out_p, acc, mask=offs_d < D)


# ---------------------------------------------------------------------------
# Local-window TMA backward (dQ + dlocal_kv with precomputed delta + exp2)
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_dq_local_tma_exp2_kernel(
    q_desc,
    lk_desc,
    go_desc,
    dq_desc,
    o_desc,
    cu_q_ptr,
    cu_k_ptr,
    lse_ptr,
    delta_ptr,
    attention_sink_ptr,
    grad_sink_ptr,
    L_SB,
    L_SH,
    D_SB,
    D_SH,
    num_documents,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU: tl.constexpr,
    HAS_SPARSE: tl.constexpr,
    NUM_LOCAL_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """TMA local-window ``dQ`` + sink gradient (accumulates onto ``dQ_sparse``)."""
    query_block = tl.program_id(0)
    bh = tl.program_id(1)
    head = bh % H
    batch = bh // H
    q_start_pos = query_block * BLOCK_M
    offs_m = q_start_pos + tl.arange(0, BLOCK_M)
    q_mask = offs_m < S

    q = tl.reshape(q_desc.load([batch, head, q_start_pos, 0]), (BLOCK_M, BLOCK_D))
    go = tl.reshape(go_desc.load([batch, head, q_start_pos, 0]), (BLOCK_M, BLOCK_D))
    lse = tl.load(lse_ptr + batch * L_SB + head * L_SH + offs_m, mask=q_mask, other=0.0)
    lse_l2 = lse * _LOG2_E

    if HAS_SPARSE:
        dq = tl.reshape(dq_desc.load([batch, head, q_start_pos, 0]), (BLOCK_M, BLOCK_D)).to(
            tl.float32
        )
        delta = tl.load(delta_ptr + batch * D_SB + head * D_SH + offs_m, mask=q_mask, other=0.0)
    else:
        o = tl.reshape(o_desc.load([batch, head, q_start_pos, 0]), (BLOCK_M, BLOCK_D))
        delta = tl.sum(go.to(tl.float32) * o.to(tl.float32), axis=1)
        tl.store(delta_ptr + batch * D_SB + head * D_SH + offs_m, delta, mask=q_mask)
        dq = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    query_start = tl.zeros((BLOCK_M,), tl.int32)
    if HAS_CU:
        query_start, _, _, _ = load_document_bounds(
            cu_q_ptr, cu_k_ptr, offs_m, num_documents, S, False
        )

    first_key = q_start_pos - WINDOW + 1
    offs_n_base = tl.arange(0, BLOCK_N)
    sc_l2 = SCALE * _LOG2_E
    for key_tile in tl.range(0, NUM_LOCAL_TILES):
        local_start = first_key + key_tile * BLOCK_N
        offs_n = local_start + offs_n_base
        k_mask = (offs_n >= 0) & (offs_n < S)
        lk = tl.reshape(lk_desc.load([batch, head, local_start, 0]), (BLOCK_N, BLOCK_D))
        scores = tl.dot(q, tl.trans(lk)) * sc_l2
        valid = causal_window_mask(offs_m, offs_n, q_mask, k_mask, WINDOW)
        if HAS_CU:
            valid &= offs_n[None, :] >= query_start[:, None]
        probs = tl.where(valid, tl.math.exp2(scores - lse_l2[:, None]), 0.0)
        gp = tl.dot(go, tl.trans(lk))
        gs = probs * (gp - delta[:, None])
        dq += tl.dot(gs.to(lk.dtype), lk) * SCALE

    dq_desc.store(
        [batch, head, q_start_pos, 0],
        tl.reshape(dq.to(q.dtype), (1, 1, BLOCK_M, BLOCK_D)),
    )

    sink = tl.load(attention_sink_ptr + head)
    sink_prob = tl.where(lse == -float("inf"), 0.0, tl.exp(sink - lse))
    sink_grad = tl.where(q_mask, -sink_prob * delta, 0.0)
    tl.store(
        grad_sink_ptr + bh * tl.cdiv(S, BLOCK_M) + query_block,
        tl.sum(sink_grad, axis=0),
    )


@triton.jit
def _bwd_dlocal_kv_tma_delta_exp2_kernel(
    q_desc,
    lk_desc,
    go_desc,
    dlk_desc,
    cu_q_ptr,
    cu_k_ptr,
    lse_ptr,
    delta_ptr,
    L_SB,
    L_SH,
    D_SB,
    D_SH,
    num_documents,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU: tl.constexpr,
    NUM_QUERY_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """TMA local-KV gradient reusing precomputed ``delta`` (drops ``output`` load)."""
    key_block = tl.program_id(0)
    bh = tl.program_id(1)
    head = bh % H
    batch = bh // H
    k_start_pos = key_block * BLOCK_N
    offs_n = k_start_pos + tl.arange(0, BLOCK_N)
    k_mask = offs_n < S
    lk = tl.reshape(lk_desc.load([batch, head, k_start_pos, 0]), (BLOCK_N, BLOCK_D))

    key_end = tl.full((BLOCK_N,), S, tl.int32)
    if HAS_CU:
        _, key_end, _, _ = load_document_bounds(
            cu_q_ptr, cu_k_ptr, offs_n, num_documents, S, False
        )

    grad_values = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    offs_m_base = tl.arange(0, BLOCK_M)
    sc_l2 = SCALE * _LOG2_E
    for query_tile in tl.range(0, NUM_QUERY_TILES):
        q_start_pos = k_start_pos + query_tile * BLOCK_M
        offs_m = q_start_pos + offs_m_base
        q_mask = offs_m < S
        q = tl.reshape(q_desc.load([batch, head, q_start_pos, 0]), (BLOCK_M, BLOCK_D))
        go = tl.reshape(go_desc.load([batch, head, q_start_pos, 0]), (BLOCK_M, BLOCK_D))
        lse_l2 = (
            tl.load(lse_ptr + batch * L_SB + head * L_SH + offs_m, mask=q_mask, other=0.0)
            * _LOG2_E
        )
        delta = tl.load(delta_ptr + batch * D_SB + head * D_SH + offs_m, mask=q_mask, other=0.0)
        valid = causal_window_mask(offs_m, offs_n, q_mask, k_mask, WINDOW)
        if HAS_CU:
            valid &= offs_m[:, None] < key_end[None, :]
        scores = tl.dot(q, tl.trans(lk)) * sc_l2
        probs = tl.where(valid, tl.math.exp2(scores - lse_l2[:, None]), 0.0)
        gp = tl.dot(go, tl.trans(lk))
        gs = probs * (gp - delta[:, None])
        grad_values += tl.dot(tl.trans(probs.to(go.dtype)), go)
        grad_values += tl.dot(tl.trans(gs.to(q.dtype)), q) * SCALE

    dlk_desc.store(
        [batch, head, k_start_pos, 0],
        tl.reshape(grad_values.to(lk.dtype), (1, 1, BLOCK_N, BLOCK_D)),
    )


@triton.jit
def _sum_heads_bhsd_kernel(
    in_ptr,
    out_ptr,
    IN_SB,
    IN_SH,
    IN_SS,
    OUT_SB,
    OUT_SS,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Vectorized head reduction ``[B, H, S, D] -> [B, 1, S, D]``."""
    pid = tl.program_id(0)
    batch = tl.program_id(1)
    offs_s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < D
    mask = s_mask[:, None] if EVEN_D else (s_mask[:, None] & d_mask[None, :])
    if EVEN_D:
        tl.multiple_of(IN_SS, 8)
        tl.multiple_of(OUT_SS, 8)
    acc = tl.zeros((BLOCK_S, BLOCK_D), tl.float32)
    base = batch * IN_SB + offs_s[:, None] * IN_SS + offs_d[None, :]
    for h in tl.static_range(H):
        acc += tl.load(
            in_ptr + base + h * IN_SH, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
    tl.store(
        out_ptr + batch * OUT_SB + offs_s[:, None] * OUT_SS + offs_d[None, :],
        acc,
        mask=mask,
    )


@triton.jit
def _sink_grad_only_kernel(
    lse_ptr,
    delta_ptr,
    attention_sink_ptr,
    grad_sink_ptr,
    L_SB,
    L_SH,
    D_SB,
    D_SH,
    H: tl.constexpr,
    S,
    BLOCK_M: tl.constexpr,
):
    query_block = tl.program_id(0)
    bh = tl.program_id(1)
    head = bh % H
    batch = bh // H
    offs_m = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    q_mask = offs_m < S
    lse = tl.load(lse_ptr + batch * L_SB + head * L_SH + offs_m, mask=q_mask, other=0.0)
    delta = tl.load(delta_ptr + batch * D_SB + head * D_SH + offs_m, mask=q_mask, other=0.0)
    sink = tl.load(attention_sink_ptr + head)
    sink_prob = tl.where(lse == -float("inf"), 0.0, tl.exp(sink - lse))
    sink_grad = tl.where(q_mask, -sink_prob * delta, 0.0)
    tl.store(
        grad_sink_ptr + bh * tl.cdiv(S, BLOCK_M) + query_block,
        tl.sum(sink_grad, axis=0),
    )


# ---------------------------------------------------------------------------
# Public Launchers & Standalone Op
# ---------------------------------------------------------------------------


def _can_use_sm120_shared_tc(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    local_kv: torch.Tensor,
    share_kv: bool,
    head_dim: int,
    heads: int,
    wide: bool,
) -> bool:
    return (
        share_kv
        and not wide
        and query.dtype == torch.bfloat16
        and sparse_kv.dtype == torch.bfloat16
        and local_kv.dtype == torch.bfloat16
        and 1 <= heads <= 16
        and 1 <= head_dim <= 128
        and query.stride(-1) == 1
        and sparse_kv.stride(-1) == 1
        and local_kv.stride(-1) == 1
    )


def gather_attn_bwd_dsparse_kv_sm120(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    selected_queries: torch.Tensor,
    block_offsets: torch.Tensor,
    output: torch.Tensor,
    grad_output: torch.Tensor,
    lse: torch.Tensor,
    *,
    scale: float,
    topk: int,
    share_kv: bool = False,
    delta: torch.Tensor | None = None,
    entries_are_flat: bool = False,
) -> torch.Tensor:
    """Standalone SM120 vectorized FP32-FMA CSR ``dsparse_kv`` (deterministic)."""
    batch, heads, seq_len, head_dim = query.shape
    sparse_seq_len = sparse_kv.shape[2]
    if topk == 0 or sparse_seq_len == 0:
        kv_heads = 1 if share_kv else heads
        return torch.zeros(
            batch, kv_heads, sparse_seq_len, head_dim, device=sparse_kv.device, dtype=sparse_kv.dtype
        )

    block_d = max(16, triton.next_power_of_2(head_dim))
    even_d = head_dim == block_d
    query = query.contiguous()
    grad_output = grad_output.contiguous()
    lse = lse.contiguous()
    selected_queries = selected_queries.contiguous()
    block_offsets = block_offsets.contiguous()

    if delta is None:
        output = output.contiguous()
        delta = torch.empty((batch, heads, seq_len), device=query.device, dtype=torch.float32)
        _compute_delta_kernel[(triton.cdiv(seq_len, 64), batch * heads)](
            output,
            grad_output,
            delta,
            output.stride(0),
            output.stride(1),
            output.stride(2),
            delta.stride(0),
            delta.stride(1),
            H=heads,
            S=seq_len,
            D=head_dim,
            EVEN_D=even_d,
            BLOCK_M=64,
            BLOCK_D=block_d,
            num_warps=4,
        )

    if sparse_kv.shape[1] == 1 and heads > 1:
        sp_view = sparse_kv.expand(-1, heads, -1, -1)
    else:
        sp_view = sparse_kv

    grad_partials = torch.empty(
        (batch, heads, sparse_seq_len, head_dim), device=sparse_kv.device, dtype=sparse_kv.dtype
    )
    hot_partials = torch.empty(
        (batch, heads, sparse_seq_len, _SPLIT_M, block_d),
        device=sparse_kv.device,
        dtype=torch.float32,
    )
    _dsparse_csr_fma_adaptive_kernel[(sparse_seq_len, batch * heads * _SPLIT_M)](
        query,
        sp_view,
        selected_queries,
        block_offsets,
        grad_output,
        lse,
        delta,
        hot_partials,
        grad_partials,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        sp_view.stride(0),
        sp_view.stride(1),
        sp_view.stride(2),
        selected_queries.stride(0),
        block_offsets.stride(0),
        lse.stride(0),
        lse.stride(1),
        delta.stride(0),
        delta.stride(1),
        grad_partials.stride(0),
        grad_partials.stride(1),
        grad_partials.stride(2),
        H=heads,
        S=seq_len,
        N=sparse_seq_len,
        D=head_dim,
        TOPK=topk,
        SCALE=scale,
        ENTRIES_ARE_FLAT=entries_are_flat,
        SPLIT_M=_SPLIT_M,
        SPLIT_THRESH=_SPLIT_THRESH,
        EVEN_D=even_d,
        BLOCK_M=8,
        BLOCK_D=block_d,
        num_warps=1,
    )
    _reduce_csr_hot_per_head_kernel[(sparse_seq_len, batch * heads)](
        hot_partials,
        block_offsets,
        grad_partials,
        block_offsets.stride(0),
        grad_partials.stride(0),
        grad_partials.stride(1),
        grad_partials.stride(2),
        H=heads,
        N=sparse_seq_len,
        D=head_dim,
        SPLIT_M=_SPLIT_M,
        SPLIT_THRESH=_SPLIT_THRESH,
        EVEN_D=even_d,
        BLOCK_D=block_d,
        num_warps=1,
    )
    if share_kv:
        out = torch.empty(
            (batch, 1, sparse_seq_len, head_dim), device=sparse_kv.device, dtype=sparse_kv.dtype
        )
        _sum_heads_bhsd_kernel[(triton.cdiv(sparse_seq_len, 32), batch)](
            grad_partials,
            out,
            grad_partials.stride(0),
            grad_partials.stride(1),
            grad_partials.stride(2),
            out.stride(0),
            out.stride(2),
            H=heads,
            S=sparse_seq_len,
            D=head_dim,
            EVEN_D=even_d,
            BLOCK_S=32,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out
    return grad_partials


def launch_forward_sm120(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    local_kv: torch.Tensor,
    kv_indices: torch.Tensor,
    attention_sink: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    sliding_window_size: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SM120-optimized forward launcher for ``gather_attn(impl='fused')``."""
    batch, heads, seq_len, head_dim = query.shape
    topk = kv_indices.shape[-1]
    sparse_seq_len = sparse_kv.shape[2]
    has_cu = cu_seqlens is not None
    num_documents = cu_seqlens.numel() - 1 if has_cu else 0
    wide = requires_int64_offsets(
        query, sparse_kv, local_kv, kv_indices, cu_seqlens, cu_seqlens_k
    )
    share_kv = (heads == 1) or (sparse_kv.stride(1) == 0 and local_kv.stride(1) == 0)
    block_d = max(16, triton.next_power_of_2(head_dim))
    even_d = head_dim == block_d

    use_tc_fwd = (
        _can_use_sm120_shared_tc(query, sparse_kv, local_kv, share_kv, head_dim, heads, wide)
        and not can_use_shared_kv_schedule(query, sparse_kv, local_kv, sliding_window_size)
        and (sliding_window_size == 0 or (can_use_tma(query) and can_use_tma(local_kv)))
    )
    if not use_tc_fwd:
        return _ORIG["launch_forward"](
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            sliding_window_size,
            scale,
        )

    output = torch.empty_like(query)
    lse = torch.empty((batch, heads, seq_len), device=query.device, dtype=torch.float32)
    has_sparse = topk > 0 and sparse_seq_len > 0

    if has_sparse:
        block_k = 32
        _fwd_sparse_tc_kernel[(seq_len, batch)](
            query,
            sparse_kv,
            kv_indices,
            cu_seqlens if has_cu else query,
            cu_seqlens_k if has_cu else query,
            attention_sink,
            output,
            lse,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            sparse_kv.stride(0),
            sparse_kv.stride(2),
            kv_indices.stride(0),
            kv_indices.stride(1),
            lse.stride(0),
            lse.stride(1),
            num_documents=num_documents,
            H=heads,
            S=seq_len,
            N=sparse_seq_len,
            D=head_dim,
            TOPK=topk,
            SCALE=scale,
            HAS_CU=has_cu,
            EVEN_D=even_d,
            BLOCK_K=block_k,
            BLOCK_D=block_d,
            num_warps=1,
        )

    if sliding_window_size > 0:
        block_m, block_n = 64, 64
        num_local_tiles = triton.cdiv(sliding_window_size + block_m - 1, block_n)
        q_desc = TensorDescriptor.from_tensor(query, [1, 1, block_m, block_d])
        lk_desc = TensorDescriptor.from_tensor(local_kv, [1, 1, block_n, block_d])
        out_desc = TensorDescriptor.from_tensor(output, [1, 1, block_m, block_d])
        _fwd_local_tma_exp2_kernel[(triton.cdiv(seq_len, block_m), batch * heads)](
            q_desc,
            lk_desc,
            out_desc,
            cu_seqlens if has_cu else query,
            cu_seqlens_k if has_cu else query,
            attention_sink,
            lse,
            lse.stride(0),
            lse.stride(1),
            num_documents=num_documents,
            H=heads,
            S=seq_len,
            D=head_dim,
            WINDOW=sliding_window_size,
            SCALE=scale,
            HAS_CU=has_cu,
            HAS_SPARSE=has_sparse,
            NUM_LOCAL_TILES=num_local_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=2,
        )
    elif not has_sparse:
        output.zero_()
        lse.copy_(attention_sink.to(torch.float32).view(1, heads, 1).expand_as(lse))

    return output, lse


def launch_backward_sm120(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    local_kv: torch.Tensor,
    kv_indices: torch.Tensor,
    selected_queries: torch.Tensor,
    block_offsets: torch.Tensor,
    attention_sink: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    output: torch.Tensor,
    lse: torch.Tensor,
    grad_output: torch.Tensor,
    sliding_window_size: int,
    share_kv: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """SM120-optimized backward launcher for ``gather_attn(impl='fused')``."""
    batch, heads, seq_len, head_dim = query.shape
    sparse_seq_len = sparse_kv.shape[2]
    topk = kv_indices.shape[-1]
    block_d = max(16, triton.next_power_of_2(head_dim))
    even_d = head_dim == block_d
    grad_output = grad_output.contiguous()
    output = output.contiguous()
    lse = lse.contiguous()

    has_cu = cu_seqlens is not None
    num_documents = cu_seqlens.numel() - 1 if has_cu else 0
    wide = requires_int64_offsets(
        query,
        sparse_kv,
        local_kv,
        kv_indices,
        selected_queries,
        block_offsets,
        output,
        grad_output,
        lse,
        cu_seqlens,
        cu_seqlens_k,
    )
    use_shared_stock = share_kv and can_use_shared_kv_schedule(
        query, sparse_kv, local_kv, sliding_window_size
    )
    if use_shared_stock or wide or head_dim > 128:
        # Stock shared schedule (H>=16) or wide/D=512: convert sorted_entries back if needed
        entries_q = (
            torch.div(selected_queries, topk, rounding_mode="floor").to(torch.int32)
            if (_PATCHED.get("index_map", False) and topk > 0)
            else selected_queries
        )
        return _ORIG["launch_backward"](
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            entries_q,
            block_offsets,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            output,
            lse,
            grad_output,
            sliding_window_size,
            share_kv,
            scale,
        )

    use_tma = can_use_tma(query) and can_use_tma(local_kv) and can_use_tma(grad_output)
    has_sparse = topk > 0 and sparse_seq_len > 0
    edge_dk_bytes = batch * seq_len * topk * head_dim * 2
    entries_are_flat = _PATCHED.get("index_map", False)

    use_two_stage = (
        entries_are_flat
        and _can_use_sm120_shared_tc(query, sparse_kv, local_kv, share_kv, head_dim, heads, wide)
        and (not has_sparse or edge_dk_bytes <= _L2_EDGE_DK_MAX_BYTES)
        and (sliding_window_size == 0 or use_tma)
    )

    if use_two_stage:
        grad_query = torch.empty_like(query)
        delta = torch.empty((batch, heads, seq_len), device=query.device, dtype=torch.float32)

        if has_sparse:
            edge_dk = torch.empty(
                (batch, seq_len, topk, head_dim), device=query.device, dtype=torch.bfloat16
            )
            s1_kernel = _bwd_sparse_tc_packed_kernel if heads <= 8 else _bwd_sparse_tc_h16_kernel
            s1_warps = 1 if heads <= 8 else 2
            s1_kernel[(seq_len, batch)](
                query,
                sparse_kv,
                kv_indices,
                cu_seqlens if has_cu else query,
                cu_seqlens_k if has_cu else query,
                output,
                grad_output,
                lse,
                grad_query,
                edge_dk,
                delta,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                sparse_kv.stride(0),
                sparse_kv.stride(2),
                kv_indices.stride(0),
                kv_indices.stride(1),
                lse.stride(0),
                lse.stride(1),
                delta.stride(0),
                delta.stride(1),
                edge_dk.stride(0),
                edge_dk.stride(1),
                edge_dk.stride(2),
                num_documents=num_documents,
                H=heads,
                S=seq_len,
                N=sparse_seq_len,
                D=head_dim,
                TOPK=topk,
                SCALE=scale,
                HAS_CU=has_cu,
                EVEN_D=even_d,
                BLOCK_K=32,
                BLOCK_D=block_d,
                num_warps=s1_warps,
            )

            grad_sparse_kv = torch.empty(
                (batch, 1, sparse_seq_len, head_dim),
                device=sparse_kv.device,
                dtype=sparse_kv.dtype,
            )
            hot_partials = torch.empty(
                (batch, sparse_seq_len, _SPLIT_M, block_d),
                device=sparse_kv.device,
                dtype=torch.float32,
            )
            _edge_dk_reduce_adaptive_kernel[(sparse_seq_len, batch * _SPLIT_M)](
                edge_dk,
                selected_queries,
                block_offsets,
                hot_partials,
                grad_sparse_kv,
                edge_dk.stride(0),
                edge_dk.stride(2),
                selected_queries.stride(0),
                block_offsets.stride(0),
                grad_sparse_kv.stride(0),
                grad_sparse_kv.stride(2),
                N=sparse_seq_len,
                D=head_dim,
                SPLIT_M=_SPLIT_M,
                SPLIT_THRESH=_SPLIT_THRESH,
                EVEN_D=even_d,
                BLOCK_M=16,
                BLOCK_D=block_d,
                num_warps=1,
            )
            _reduce_hot_only_kernel[(sparse_seq_len, batch)](
                hot_partials,
                block_offsets,
                grad_sparse_kv,
                block_offsets.stride(0),
                grad_sparse_kv.stride(0),
                grad_sparse_kv.stride(2),
                N=sparse_seq_len,
                D=head_dim,
                SPLIT_M=_SPLIT_M,
                SPLIT_THRESH=_SPLIT_THRESH,
                EVEN_D=even_d,
                BLOCK_D=block_d,
                num_warps=1,
            )
        else:
            grad_sparse_kv = torch.zeros(
                (batch, 1, sparse_seq_len, head_dim),
                device=sparse_kv.device,
                dtype=sparse_kv.dtype,
            )

        if sliding_window_size > 0:
            bm, bn = 64, 64
            num_local_key_tiles = triton.cdiv(sliding_window_size + bm - 1, bn)
            num_local_query_tiles = triton.cdiv(sliding_window_size + bn - 1, bm)
            q_desc = TensorDescriptor.from_tensor(query, [1, 1, bm, block_d])
            lk_desc = TensorDescriptor.from_tensor(local_kv, [1, 1, bn, block_d])
            go_desc = TensorDescriptor.from_tensor(grad_output, [1, 1, bm, block_d])
            dq_desc = TensorDescriptor.from_tensor(grad_query, [1, 1, bm, block_d])
            o_desc = TensorDescriptor.from_tensor(output, [1, 1, bm, block_d])
            grad_sink_partials = torch.empty(
                (batch, heads, triton.cdiv(seq_len, bm)),
                device=query.device,
                dtype=torch.float32,
            )
            _bwd_dq_local_tma_exp2_kernel[(triton.cdiv(seq_len, bm), batch * heads)](
                q_desc,
                lk_desc,
                go_desc,
                dq_desc,
                o_desc,
                cu_seqlens if has_cu else query,
                cu_seqlens_k if has_cu else query,
                lse,
                delta,
                attention_sink,
                grad_sink_partials,
                lse.stride(0),
                lse.stride(1),
                delta.stride(0),
                delta.stride(1),
                num_documents=num_documents,
                H=heads,
                S=seq_len,
                D=head_dim,
                WINDOW=sliding_window_size,
                SCALE=scale,
                HAS_CU=has_cu,
                HAS_SPARSE=has_sparse,
                NUM_LOCAL_TILES=num_local_key_tiles,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=2,
            )
            grad_sink_fp32 = grad_sink_partials.sum(dim=(0, 2))

            grad_local_partials = torch.empty(
                (batch, heads, seq_len, head_dim),
                device=local_kv.device,
                dtype=local_kv.dtype,
            )
            dlk_desc = TensorDescriptor.from_tensor(grad_local_partials, [1, 1, bn, block_d])
            _bwd_dlocal_kv_tma_delta_exp2_kernel[(triton.cdiv(seq_len, bn), batch * heads)](
                q_desc,
                lk_desc,
                go_desc,
                dlk_desc,
                cu_seqlens if has_cu else query,
                cu_seqlens_k if has_cu else query,
                lse,
                delta,
                lse.stride(0),
                lse.stride(1),
                delta.stride(0),
                delta.stride(1),
                num_documents=num_documents,
                H=heads,
                S=seq_len,
                D=head_dim,
                WINDOW=sliding_window_size,
                SCALE=scale,
                HAS_CU=has_cu,
                NUM_QUERY_TILES=num_local_query_tiles,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=3,
            )
            grad_local_kv = torch.empty(
                (batch, 1, seq_len, head_dim),
                device=local_kv.device,
                dtype=local_kv.dtype,
            )
            _sum_heads_bhsd_kernel[(triton.cdiv(seq_len, 32), batch)](
                grad_local_partials,
                grad_local_kv,
                grad_local_partials.stride(0),
                grad_local_partials.stride(1),
                grad_local_partials.stride(2),
                grad_local_kv.stride(0),
                grad_local_kv.stride(2),
                H=heads,
                S=seq_len,
                D=head_dim,
                EVEN_D=even_d,
                BLOCK_S=32,
                BLOCK_D=block_d,
                num_warps=4,
            )
        else:
            if not has_sparse:
                grad_query.zero_()
                _compute_delta_kernel[(triton.cdiv(seq_len, 64), batch * heads)](
                    output,
                    grad_output,
                    delta,
                    output.stride(0),
                    output.stride(1),
                    output.stride(2),
                    delta.stride(0),
                    delta.stride(1),
                    H=heads,
                    S=seq_len,
                    D=head_dim,
                    EVEN_D=even_d,
                    BLOCK_M=64,
                    BLOCK_D=block_d,
                    num_warps=4,
                )
            grad_sink_partials = torch.empty(
                (batch, heads, triton.cdiv(seq_len, 64)),
                device=query.device,
                dtype=torch.float32,
            )
            _sink_grad_only_kernel[(triton.cdiv(seq_len, 64), batch * heads)](
                lse,
                delta,
                attention_sink,
                grad_sink_partials,
                lse.stride(0),
                lse.stride(1),
                delta.stride(0),
                delta.stride(1),
                H=heads,
                S=seq_len,
                BLOCK_M=64,
                num_warps=4,
            )
            grad_sink_fp32 = grad_sink_partials.sum(dim=(0, 2))
            grad_local_kv = torch.zeros(
                (batch, 1, seq_len, head_dim),
                device=local_kv.device,
                dtype=local_kv.dtype,
            )

        return grad_query, grad_sparse_kv, grad_local_kv, grad_sink_fp32.to(attention_sink.dtype)

    # General path (share_kv=False, H>16, non-bf16, or large edge_dk):
    # Reuse stock dq/dlocal + our vectorized FP32-FMA CSR dsparse_kv (no 15/16 zero-pad!)
    from attn_gym.sparse.gather_attn.impl.triton import backward as bwd_mod

    entries_q = (
        torch.div(selected_queries, topk, rounding_mode="floor").to(torch.int32)
        if (entries_are_flat and topk > 0)
        else selected_queries
    )
    # Note: stock bwd_dq needs sparse_kv for dq_sparse; run stock dq+dlocal only, skip stock _BWD_DSPARSE_KV
    dq_tiles = bwd_mod.select_tiles(
        bwd_mod.GENERIC_DQ_TILES, block_d, query.element_size(), query.device
    )
    dlocal_tiles = bwd_mod.select_tiles(
        bwd_mod.GENERIC_DLOCAL_KV_TILES, block_d, query.element_size(), query.device
    )
    grad_query = torch.empty_like(query)
    grad_local_kv = torch.empty(
        (batch, heads, seq_len, head_dim), device=local_kv.device, dtype=local_kv.dtype
    )
    bm, bn, nw, ns, *_ = dq_tiles
    num_local_key_tiles = (
        triton.cdiv(sliding_window_size + bm - 1, bn) if sliding_window_size else 0
    )
    grad_sink_partials = torch.empty(
        batch, heads, triton.cdiv(seq_len, bm), device=query.device, dtype=torch.float32
    )
    bwd_mod._gather_attn_bwd_dq[(triton.cdiv(seq_len, bm), batch * heads)](
        query,
        sparse_kv,
        local_kv,
        kv_indices,
        cu_seqlens,
        cu_seqlens_k,
        output,
        grad_output,
        lse,
        attention_sink,
        grad_query,
        grad_sink_partials,
        QUERY_STRIDES=query.stride(),
        SPARSE_KV_STRIDES=sparse_kv.stride(),
        LOCAL_KV_STRIDES=local_kv.stride(),
        KV_INDICES_STRIDES=kv_indices.stride(),
        num_documents=num_documents,
        LSE_STRIDES=lse.stride(),
        H=heads,
        S=seq_len,
        D=head_dim,
        SPARSE_SEQ_LEN=sparse_seq_len,
        TOPK=topk,
        WINDOW=sliding_window_size,
        SCALE=scale,
        HAS_CU_SEQLENS=has_cu,
        WIDE=wide,
        NUM_LOCAL_TILES=num_local_key_tiles,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_D=block_d,
        num_warps=nw,
        num_stages=ns,
    )
    grad_sink_fp32 = grad_sink_partials.sum(dim=(0, 2))

    bm, bn, nw, ns, *_ = dlocal_tiles
    num_local_query_tiles = (
        triton.cdiv(sliding_window_size + bn - 1, bm) if sliding_window_size else 0
    )
    local_grid = (triton.cdiv(seq_len, bn), batch * heads)
    if sliding_window_size == 0:
        grad_local_kv.zero_()
    elif use_tma:
        bwd_mod._BWD_DLOCAL_KV_TMA[local_grid](
            TensorDescriptor.from_tensor(query, [1, 1, bm, block_d]),
            TensorDescriptor.from_tensor(local_kv, [1, 1, bn, block_d]),
            cu_seqlens,
            cu_seqlens_k,
            TensorDescriptor.from_tensor(output, [1, 1, bm, block_d]),
            TensorDescriptor.from_tensor(grad_output, [1, 1, bm, block_d]),
            lse,
            TensorDescriptor.from_tensor(grad_local_kv, [1, 1, bn, block_d]),
            num_documents=num_documents,
            LSE_STRIDES=lse.stride(),
            H=heads,
            S=seq_len,
            D=head_dim,
            WINDOW=sliding_window_size,
            SCALE=scale,
            HAS_CU_SEQLENS=has_cu,
            WIDE=wide,
            NUM_QUERY_TILES=num_local_query_tiles,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_D=block_d,
        )
    else:
        bwd_mod._gather_attn_bwd_dlocal_kv[local_grid](
            query,
            local_kv,
            cu_seqlens,
            cu_seqlens_k,
            output,
            grad_output,
            lse,
            grad_local_kv,
            QUERY_STRIDES=query.stride(),
            LOCAL_KV_STRIDES=local_kv.stride(),
            GRAD_LOCAL_KV_STRIDES=grad_local_kv.stride(),
            num_documents=num_documents,
            LSE_STRIDES=lse.stride(),
            H=heads,
            S=seq_len,
            D=head_dim,
            WINDOW=sliding_window_size,
            SCALE=scale,
            HAS_CU_SEQLENS=has_cu,
            WIDE=wide,
            NUM_QUERY_TILES=num_local_query_tiles,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_D=block_d,
            num_warps=nw,
            num_stages=ns,
        )

    grad_sparse_kv = gather_attn_bwd_dsparse_kv_sm120(
        query,
        sparse_kv,
        selected_queries if entries_are_flat else entries_q,
        block_offsets,
        output,
        grad_output,
        lse,
        scale=scale,
        topk=topk,
        share_kv=share_kv,
        entries_are_flat=entries_are_flat,
    )
    if share_kv:
        grad_local_kv = grad_local_kv.sum(dim=1, keepdim=True)
    return grad_query, grad_sparse_kv, grad_local_kv, grad_sink_fp32.to(attention_sink.dtype)


# ---------------------------------------------------------------------------
# Idempotent Monkeypatch Installer
# ---------------------------------------------------------------------------

_ORIG: dict = {}
_PATCHED: dict[str, bool] = {}


def install_v41_attn_sm120(
    *,
    patch_forward: bool = True,
    patch_backward: bool = True,
    patch_index_map: bool = True,
) -> None:
    """Install SM120 Triton gather_attn kernels via clean monkeypatch (idempotent)."""
    from attn_gym.sparse.gather_attn.impl.triton import backward as bwd_mod
    from attn_gym.sparse.gather_attn.impl.triton import forward as fwd_mod
    from attn_gym.sparse.gather_attn.impl.triton import ops as ops_mod

    if "launch_forward" not in _ORIG:
        _ORIG["launch_forward"] = ops_mod._launch_forward
    if "launch_backward" not in _ORIG:
        _ORIG["launch_backward"] = ops_mod._launch_backward
    if "build_index_query_map" not in _ORIG:
        _ORIG["build_index_query_map"] = ops_mod._build_index_query_map

    if patch_index_map:
        ops_mod._build_index_query_map = build_index_query_map_sm120
        bwd_mod._build_index_query_map = build_index_query_map_sm120
        _PATCHED["index_map"] = True
    if patch_forward:
        ops_mod._launch_forward = launch_forward_sm120
        fwd_mod._launch_forward = launch_forward_sm120
        _PATCHED["forward"] = True
    if patch_backward:
        ops_mod._launch_backward = launch_backward_sm120
        bwd_mod._launch_backward = launch_backward_sm120
        _PATCHED["backward"] = True


def uninstall_v41_attn_sm120() -> None:
    """Restore stock Attention Gym Triton launchers (for A/B tests)."""
    from attn_gym.sparse.gather_attn.impl.triton import backward as bwd_mod
    from attn_gym.sparse.gather_attn.impl.triton import forward as fwd_mod
    from attn_gym.sparse.gather_attn.impl.triton import ops as ops_mod

    if "build_index_query_map" in _ORIG:
        ops_mod._build_index_query_map = _ORIG["build_index_query_map"]
        bwd_mod._build_index_query_map = _ORIG["build_index_query_map"]
    if "launch_forward" in _ORIG:
        ops_mod._launch_forward = _ORIG["launch_forward"]
        fwd_mod._launch_forward = _ORIG["launch_forward"]
    if "launch_backward" in _ORIG:
        ops_mod._launch_backward = _ORIG["launch_backward"]
        bwd_mod._launch_backward = _ORIG["launch_backward"]
    _PATCHED.clear()

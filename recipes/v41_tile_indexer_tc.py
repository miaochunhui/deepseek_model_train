"""SM120 Tensor-Core + fused register-resident online Top-K indexer for DeepSeek-V4.1.

Replaces the scalar HBM-materializing score + PyTorch mbtopk + sort pipeline
(``recipes/v41_tile_indexer.py``) with fused SM120 BF16 Tensor-Core
(``HMMA.16816.F32``) kernels that keep scores and running Top-K completely
register-resident and emit descending-sorted document-local ``topk_indices_BLK``
directly without ever materializing ``[T, N]`` in HBM.

Three core hot paths are fused:

1. ``FULL`` mode (both ``FULL_nopool`` and ``FULL_pool``):
   - Fast SM120 CUDA path (``H=8, D=32, K<=32, N<=65535, bf16``):
     8 warps/CTA (16 queries/CTA, 2 queries x 8 heads = 16 rows per warp =
     exact ``m16n8k16`` M-tile with zero head padding and 16x K-tile reuse via
     multi-stage ``cp.async`` + conflict-free ``ldmatrix.x4``).
     3-stage butterfly reduce-scatter across heads puts 1 of 32 keys in each
     warp lane with each 8-key candidate block naturally grouped into 8
     contiguous lanes.  Threshold-pruned warp-level online Top-32 skips sorting
     completely when no candidate beats the 32nd-best score, uses a 4-cycle
     ballot+shuffle fast insert for 1-4 hits, and falls back to register
     bitonic merge only on early tiles.
   - Pool-producing ``FULL_pool`` layers fuse block-max reduction (3 shuffles
     per 8-key block), newest-block pinning, and register-resident Top-C block
     selection into the exact same kernel, emitting a compact ``[T, C]`` int32
     block table instead of a ``[T, N]`` boolean mask.
   - General Triton Tensor-Core path (``tl.dot`` + ``tl.topk`` / bitonic merge)
     covers arbitrary ``(H, D, K, N, C, fp32/bf16)`` without ``[T, N]``
     materialization and without silent fallback to the eager reference.

2. ``REINDEX`` mode (sparse candidate blocks):
   - Fast SM120 CUDA path uses 1 warp/query with ``K_cand @ Q^T``
     (``M=16`` keys x ``N=8`` heads = zero padding, zero SMEM, zero barriers),
     scoring ONLY the ``C`` candidate blocks per query.
   - Accepts either the compact ``[T, C]`` int32 block table produced by
     ``FULL_pool`` or a legacy ``[T, N]`` boolean mask (extracted on device via
     a single zero-sync kernel).

3. Differentiable ``student_logits_tc`` and ``tile_teacher``:
   - ``student_logits_tc`` uses SM120 ``HMMA.16816.F32`` forward + backward
     (with warp-coalesced ``dk`` scatter-add and zero-grad skipping) for
     ``(H=8, D=32, K=32, bf16)``, and Triton kernels for general shapes.
   - ``tile_teacher`` keeps the single-kernel fused teacher probability pass.

All paths have static shapes, zero host sync, and are CUDA-Graph capture safe.

Integration API::

    from recipes.v41_tile_indexer_tc import (
        install_v41_tile_indexer_tc,
        uninstall_v41_tile_indexer_tc,
    )
    install_v41_tile_indexer_tc(tile_teacher=True, tile_inner=True)
"""

from __future__ import annotations

import hashlib
import math
import os
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

__all__ = [
    "install_v41_tile_indexer_tc",
    "uninstall_v41_tile_indexer_tc",
    "tile_teacher",
    "inner_select_tc",
    "inner_reindex_tc",
    "student_logits_tc",
    "selection_params_tile",
    "candidate_blocks_to_mask",
    "mask_to_candidate_blocks",
]


# ---------------------------------------------------------------------------
# Identity-keyed cache for derived per-metadata index tensors (CUDA Graph safe:
# weakref rejects recycled ids; graph replay recomputes captured ops in place).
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


def _pow2_ge(n: int) -> int:
    return 1 << max(0, int(math.ceil(math.log2(max(int(n), 1)))))


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# SM120 Native CUDA Extension (HMMA.16816.F32 + warp-level register Top-K)
# ---------------------------------------------------------------------------

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void cp_async_16(void* dst, const void* src, int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(src), "r"(src_bytes)
    );
}

__device__ __forceinline__ int32_t pack_bf16_score(float s, int32_t idx, bool valid) {
    if (!valid) return INT32_MIN;
    if (s == 0.0f) s = 0.0f;
    uint16_t u = __bfloat16_as_ushort(__float2bfloat16(s));
    int16_t b = static_cast<int16_t>(u);
    int32_t ord = static_cast<int32_t>(static_cast<int16_t>(b ^ ((b >> 15) & 0x7FFF)));
    return (ord << 16) | (0xFFFF - (idx & 0xFFFF));
}

__device__ __forceinline__ float unpack_bf16_score(int32_t packed) {
    if (packed == INT32_MIN) return -INFINITY;
    int16_t ord = static_cast<int16_t>(packed >> 16);
    int16_t b = static_cast<int16_t>(ord ^ ((ord >> 15) & 0x7FFF));
    return __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(b)));
}

__device__ __forceinline__ int32_t warp_bitonic_merge_desc(int32_t best, int32_t x, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        bool dir = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int32_t peer = __shfl_xor_sync(0xffffffff, x, stride);
            bool is_upper = (lane & stride) != 0;
            x = (dir == is_upper) ? max(x, peer) : min(x, peer);
        }
    }
    int32_t m = max(best, x);
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        int32_t peer = __shfl_xor_sync(0xffffffff, m, stride);
        bool is_upper = (lane & stride) != 0;
        m = is_upper ? min(m, peer) : max(m, peer);
    }
    return m;
}

__device__ __forceinline__ void warp_topk32_buffered(
    int32_t& best, int32_t& buf, int& buf_cnt, float& tau_f,
    float sc, int32_t key_idx, bool valid, int lane
) {
    bool beat = valid && (sc > tau_f);
    uint32_t m = __ballot_sync(0xffffffff, beat);
    if (m == 0) return;

    int32_t p = beat ? pack_bf16_score(sc, key_idx, true) : INT32_MIN;
    int cnt = __popc(m);

    if (buf_cnt + cnt < 32 && cnt <= 4) {
        while (m) {
            int src = __ffs(m) - 1;
            m &= m - 1;
            int32_t val = __shfl_sync(0xffffffff, p, src);
            if (lane == buf_cnt) buf = val;
            buf_cnt++;
        }
        return;
    }

    if (buf_cnt > 0) {
        best = warp_bitonic_merge_desc(best, buf, lane);
        buf = INT32_MIN;
        buf_cnt = 0;
        tau_f = unpack_bf16_score(__shfl_sync(0xffffffff, best, 31));
        beat = valid && (sc > tau_f);
        m = __ballot_sync(0xffffffff, beat);
        if (m == 0) return;
        cnt = __popc(m);
        if (cnt <= 4) {
            while (m) {
                int src = __ffs(m) - 1;
                m &= m - 1;
                int32_t val = __shfl_sync(0xffffffff, p, src);
                if (lane == buf_cnt) buf = val;
                buf_cnt++;
            }
            return;
        }
    }
    best = warp_bitonic_merge_desc(best, p, lane);
    tau_f = unpack_bf16_score(__shfl_sync(0xffffffff, best, 31));
}

__device__ __forceinline__ void warp_cand_filtered_kqt(
    int32_t& cbest, float& ctau_f, float sc, int32_t blk_id, int32_t last_blk, bool valid, int C_blocks, int lane
) {
    bool hit = (valid && (sc > ctau_f)) || (blk_id == last_blk);
    if (__ballot_sync(0xffffffff, hit) == 0) return;

    float bm = valid ? __bfloat162float(__float2bfloat16(sc)) : -INFINITY;
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 16));
    if (blk_id == last_blk) bm = INFINITY;
    int32_t pb = pack_bf16_score(bm, blk_id, bm > -INFINITY);
    int32_t ctau = __shfl_sync(0xffffffff, cbest, C_blocks - 1);
    uint32_t cm = __ballot_sync(0xffffffff, (lane < 4) && (pb > ctau));
    while (cm) {
        int src = __ffs(cm) - 1;
        cm &= cm - 1;
        int32_t val = __shfl_sync(0xffffffff, pb, src);
        if (val > __shfl_sync(0xffffffff, cbest, C_blocks - 1)) {
            int rank = __popc(__ballot_sync(0xffffffff, (lane < C_blocks) && (cbest > val)));
            int32_t shifted = __shfl_up_sync(0xffffffff, cbest, 1);
            if (lane > rank && lane < C_blocks) cbest = shifted;
            else if (lane == rank) cbest = val;
        }
    }
    ctau_f = unpack_bf16_score(__shfl_sync(0xffffffff, cbest, C_blocks - 1));
}

__device__ __forceinline__ void warp_topk32_update(int32_t& best, int32_t cand, int lane) {
    int32_t tau = __shfl_sync(0xffffffff, best, 31);
    uint32_t beat_mask = __ballot_sync(0xffffffff, cand > tau);
    if (beat_mask == 0) return;

    int cnt = __popc(beat_mask);
    if (cnt <= 4) {
        while (beat_mask) {
            int src = __ffs(beat_mask) - 1;
            beat_mask &= beat_mask - 1;
            int32_t val = __shfl_sync(0xffffffff, cand, src);
            if (val > __shfl_sync(0xffffffff, best, 31)) {
                int rank = __popc(__ballot_sync(0xffffffff, best > val));
                int32_t shifted = __shfl_up_sync(0xffffffff, best, 1);
                if (lane > rank) best = shifted;
                else if (lane == rank) best = val;
            }
        }
        return;
    }

    best = warp_bitonic_merge_desc(best, cand, lane);
}

__device__ __forceinline__ int32_t warp_sort32_desc(int32_t x, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        bool dir = ((lane & size) != 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int32_t peer = __shfl_xor_sync(0xffffffff, x, stride);
            bool is_upper = (lane & stride) != 0;
            x = (dir == is_upper) ? max(x, peer) : min(x, peer);
        }
    }
    return x;
}

template<bool ROUND_BF16>
__device__ __forceinline__ float relu_mul(float d, float w) {
    if constexpr (ROUND_BF16) {
        d = __bfloat162float(__float2bfloat16(d));
        float r = d > 0.0f ? d : 0.0f;
        return __bfloat162float(__float2bfloat16(r * w));
    } else {
        return (d > 0.0f ? d : 0.0f) * w;
    }
}

// ---------------------------------------------------------------------------
// Kernel 0: Fused document interval computation (1 kernel replacing 12 ops)
// ---------------------------------------------------------------------------
__global__ void selection_params_kernel(
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ cu_k,
    int32_t* __restrict__ pool_start_out,
    int32_t* __restrict__ newest_out,
    int num_tokens,
    int num_docs,
    int ratio
) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= num_tokens) return;
    int lo = 0, hi = num_docs;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_q[mid + 1] <= pos) lo = mid + 1;
        else hi = mid;
    }
    int d = (lo < num_docs) ? lo : (num_docs - 1);
    int ps = cu_k[d];
    int pe = cu_k[d + 1];
    int loc = pos - cu_q[d];
    int end = ps + (loc + 1) / ratio;
    if (end > pe) end = pe;
    pool_start_out[pos] = ps;
    newest_out[pos] = end - 1;
}

// ---------------------------------------------------------------------------
// Kernel 1: FULL mode (nopool & fused pool) SM120 HMMA.16816.F32 K@Q^T +
// buffered lazy-merge warp Top-32 + 2-instruction filtered candidate pool
// ---------------------------------------------------------------------------
template<bool HAS_POOL, bool ROUND_BF16, int BN, int STAGES, int WARPS, int QPW>
__global__ void __launch_bounds__(WARPS * 32, 3) indexer_full_sm120_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ W,
    const int32_t* __restrict__ pool_start,
    const int32_t* __restrict__ newest,
    int64_t* __restrict__ out_idx,
    int32_t* __restrict__ out_cand,
    int T, int N, int C_blocks
) {
    constexpr int BM_Q = WARPS * QPW;
    constexpr int THREADS = WARPS * 32;
    constexpr int K_STRIDE = 40; // 80 bytes/row -> 0 bank conflicts for ldmatrix.x4

    __shared__ __align__(16) __nv_bfloat16 smem_K[STAGES][BN * K_STRIDE];
    __shared__ int32_t smem_min_ps;
    __shared__ int32_t smem_max_ne;

    int pid = gridDim.x - 1 - blockIdx.x;
    int q_base = pid * BM_Q;
    int tid_all = threadIdx.x;
    int warp_id = tid_all >> 5;
    int lane = tid_all & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;

    int q_id[QPW], ps[QPW], ne[QPW];
    bool q_has[QPW];
    int warp_min_ps = N, warp_max_ne = -1;
    #pragma unroll
    for (int i = 0; i < QPW; ++i) {
        q_id[i] = q_base + warp_id * QPW + i;
        ps[i] = (q_id[i] < T) ? pool_start[q_id[i]] : 0;
        ne[i] = (q_id[i] < T) ? newest[q_id[i]] : -1;
        q_has[i] = (q_id[i] < T) && (ne[i] >= ps[i]);
        if (q_has[i]) {
            warp_min_ps = min(warp_min_ps, ps[i]);
            warp_max_ne = max(warp_max_ne, ne[i]);
        }
    }

    if (tid_all == 0) {
        smem_min_ps = N;
        smem_max_ne = -1;
    }
    __syncthreads();
    if (lane == 0 && warp_max_ne >= warp_min_ps) {
        atomicMin(&smem_min_ps, warp_min_ps);
        atomicMax(&smem_max_ne, warp_max_ne);
    }
    __syncthreads();

    int cta_min_ps = smem_min_ps;
    int cta_max_ne = smem_max_ne;
    if (cta_max_ne < cta_min_ps || cta_max_ne < 0) {
        #pragma unroll
        for (int i = 0; i < QPW; ++i) {
            if (q_id[i] < T) {
                out_idx[static_cast<int64_t>(q_id[i]) * 32 + lane] = -1;
                if constexpr (HAS_POOL) {
                    if (lane < C_blocks) out_cand[static_cast<int64_t>(q_id[i]) * C_blocks + lane] = -1;
                }
            }
        }
        return;
    }

    uint32_t b0_0[QPW], b1_0[QPW], b0_1[QPW], b1_1[QPW];
    __nv_bfloat162 w_bf2[QPW];
    #pragma unroll
    for (int i = 0; i < QPW; ++i) {
        if (q_id[i] < T) {
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(
                Q + (static_cast<int64_t>(q_id[i]) * 8 + groupID) * 32);
            b0_0[i] = qp[tid];
            b1_0[i] = qp[tid + 4];
            b0_1[i] = qp[tid + 8];
            b1_1[i] = qp[tid + 12];
            __nv_bfloat16 we = W[static_cast<int64_t>(q_id[i]) * 8 + tid * 2 + 0];
            __nv_bfloat16 wo = W[static_cast<int64_t>(q_id[i]) * 8 + tid * 2 + 1];
            w_bf2[i] = __halves2bfloat162(we, wo);
        } else {
            b0_0[i] = b1_0[i] = b0_1[i] = b1_1[i] = 0;
            w_bf2[i] = __float2bfloat162_rn(0.0f);
        }
    }

    int32_t best[QPW], buf[QPW], cbest[QPW], last_blk[QPW];
    int buf_cnt[QPW];
    float tau_f[QPW], ctau_f[QPW];
    #pragma unroll
    for (int i = 0; i < QPW; ++i) {
        best[i] = INT32_MIN;
        buf[i] = INT32_MIN;
        buf_cnt[i] = 0;
        cbest[i] = INT32_MIN;
        tau_f[i] = -INFINITY;
        ctau_f[i] = -INFINITY;
        last_blk[i] = q_has[i] ? (ne[i] >> 3) : -1;
    }

    int nb_start = cta_min_ps / BN;
    int nb_end = min(cta_max_ne, N - 1) / BN + 1;
    int num_tiles = nb_end - nb_start;

    auto issue_load = [&](int tile_idx, int stage) {
        int base_n = (nb_start + tile_idx) * BN;
        constexpr int TOTAL_CHUNKS = BN * 4;
        #pragma unroll
        for (int idx = tid_all; idx < TOTAL_CHUNKS; idx += THREADS) {
            int row = idx >> 2;
            int col8 = (idx & 3) * 8;
            int g_row = base_n + row;
            int src_bytes = (g_row < N) ? 16 : 0;
            cp_async_16(
                &smem_K[stage][row * K_STRIDE + col8],
                K + static_cast<int64_t>(min(g_row, N - 1)) * 32 + col8,
                src_bytes);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    int preload = min(STAGES - 1, num_tiles);
    for (int t = 0; t < preload; ++t) issue_load(t, t);

    int ldm_a_row = (lane & 7) + ((lane & 8) ? 8 : 0);
    int ldm_a_col = (lane & 16) ? 8 : 0;
    int key_in_32 = tid * 8 + groupID;
    const __nv_bfloat162 z2 = __float2bfloat162_rn(0.0f);

    for (int t = 0; t < num_tiles; ++t) {
        if (t + STAGES - 1 < num_tiles) {
            issue_load(t + STAGES - 1, (t + STAGES - 1) % STAGES);
            asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 1));
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        int stage = t % STAGES;
        int tile_base = (nb_start + t) * BN;

        if (tile_base + BN > warp_min_ps && tile_base <= warp_max_ne) {
            #pragma unroll 1
            for (int sub = 0; sub < BN; sub += 32) {
                int sub_base = tile_base + sub;
                if (sub_base + 32 <= warp_min_ps || sub_base > warp_max_ne) continue;

                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                float s0[QPW], s1[QPW], s2[QPW], s3[QPW];

                int r0 = sub + ldm_a_row;
                ldmatrix_x4(a0, a1, a2, a3, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[stage][r0 * K_STRIDE + ldm_a_col])));
                ldmatrix_x4(b0, b1, b2, b3, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[stage][r0 * K_STRIDE + ldm_a_col + 16])));
                #pragma unroll
                for (int i = 0; i < QPW; ++i) {
                    float d0, d1, d2, d3;
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0[i], b1_0[i], 0.f, 0.f, 0.f, 0.f);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, b0, b1, b2, b3, b0_1[i], b1_1[i], d0, d1, d2, d3);
                    if constexpr (ROUND_BF16) {
                        float2 f01 = __bfloat1622float2(__hmul2(__hmax2(__float22bfloat162_rn(make_float2(d0, d1)), z2), w_bf2[i]));
                        float2 f23 = __bfloat1622float2(__hmul2(__hmax2(__float22bfloat162_rn(make_float2(d2, d3)), z2), w_bf2[i]));
                        s0[i] = f01.x + f01.y; s1[i] = f23.x + f23.y;
                    } else {
                        float2 wf = __bfloat1622float2(w_bf2[i]);
                        s0[i] = fmaxf(d0, 0.f) * wf.x + fmaxf(d1, 0.f) * wf.y;
                        s1[i] = fmaxf(d2, 0.f) * wf.x + fmaxf(d3, 0.f) * wf.y;
                    }
                }

                int r1 = sub + 16 + ldm_a_row;
                ldmatrix_x4(a0, a1, a2, a3, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[stage][r1 * K_STRIDE + ldm_a_col])));
                ldmatrix_x4(b0, b1, b2, b3, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[stage][r1 * K_STRIDE + ldm_a_col + 16])));
                #pragma unroll
                for (int i = 0; i < QPW; ++i) {
                    float d0, d1, d2, d3;
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0[i], b1_0[i], 0.f, 0.f, 0.f, 0.f);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, b0, b1, b2, b3, b0_1[i], b1_1[i], d0, d1, d2, d3);
                    if constexpr (ROUND_BF16) {
                        float2 f01 = __bfloat1622float2(__hmul2(__hmax2(__float22bfloat162_rn(make_float2(d0, d1)), z2), w_bf2[i]));
                        float2 f23 = __bfloat1622float2(__hmul2(__hmax2(__float22bfloat162_rn(make_float2(d2, d3)), z2), w_bf2[i]));
                        s2[i] = f01.x + f01.y; s3[i] = f23.x + f23.y;
                    } else {
                        float2 wf = __bfloat1622float2(w_bf2[i]);
                        s2[i] = fmaxf(d0, 0.f) * wf.x + fmaxf(d1, 0.f) * wf.y;
                        s3[i] = fmaxf(d2, 0.f) * wf.x + fmaxf(d3, 0.f) * wf.y;
                    }
                }

                int32_t key_idx = sub_base + key_in_32;
                int32_t blk_id = key_idx >> 3;

                #pragma unroll
                for (int i = 0; i < QPW; ++i) {
                    float u0 = ((tid & 2) ? s2[i] : s0[i]) + __shfl_xor_sync(0xffffffff, (tid & 2) ? s0[i] : s2[i], 2);
                    float u1 = ((tid & 2) ? s3[i] : s1[i]) + __shfl_xor_sync(0xffffffff, (tid & 2) ? s1[i] : s3[i], 2);
                    float sc = ((tid & 1) ? u1 : u0) + __shfl_xor_sync(0xffffffff, (tid & 1) ? u0 : u1, 1);

                    bool val = q_has[i] && (key_idx >= ps[i]) && (key_idx <= ne[i]) && (key_idx < N);
                    warp_topk32_buffered(best[i], buf[i], buf_cnt[i], tau_f[i], sc, key_idx, val, lane);
                    if constexpr (HAS_POOL) {
                        warp_cand_filtered_kqt(cbest[i], ctau_f[i], sc, blk_id, last_blk[i], val, C_blocks, lane);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < QPW; ++i) {
        if (q_id[i] < T) {
            if (buf_cnt[i] > 0) {
                best[i] = warp_bitonic_merge_desc(best[i], buf[i], lane);
            }
            int32_t loc = (best[i] == INT32_MIN) ? -1 : ((0xFFFF - (best[i] & 0xFFFF)) - ps[i]);
            loc = warp_sort32_desc(loc, lane);
            out_idx[static_cast<int64_t>(q_id[i]) * 32 + lane] = static_cast<int64_t>(loc);
            if constexpr (HAS_POOL) {
                if (lane < C_blocks) {
                    out_cand[static_cast<int64_t>(q_id[i]) * C_blocks + lane] =
                        (cbest[i] == INT32_MIN) ? -1 : (0xFFFF - (cbest[i] & 0xFFFF));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: REINDEX mode SM120 HMMA.16816.F32 (K_cand @ Q^T, 1 warp/query)
// ---------------------------------------------------------------------------
template<bool ROUND_BF16>
__global__ void __launch_bounds__(256) indexer_reindex_sm120_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ W,
    const int32_t* __restrict__ cand_blocks,
    const int32_t* __restrict__ pool_start,
    const int32_t* __restrict__ newest,
    int64_t* __restrict__ out_idx,
    int T, int N, int C_blocks
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (q >= T) return;

    int ps = pool_start[q];
    int ne = newest[q];
    if (ne < ps) {
        out_idx[static_cast<int64_t>(q) * 32 + lane] = -1;
        return;
    }

    int groupID = lane >> 2;
    int tid = lane & 3;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(Q + (static_cast<int64_t>(q) * 8 + groupID) * 32);
    uint32_t b0_0 = qp[tid];
    uint32_t b1_0 = qp[tid + 4];
    uint32_t b0_1 = qp[tid + 8];
    uint32_t b1_1 = qp[tid + 12];
    float w_even = __bfloat162float(W[static_cast<int64_t>(q) * 8 + tid * 2 + 0]);
    float w_odd  = __bfloat162float(W[static_cast<int64_t>(q) * 8 + tid * 2 + 1]);

    int32_t best = INT32_MIN;
    const int32_t* cb_row = cand_blocks + static_cast<int64_t>(q) * C_blocks;

    for (int c = 0; c < C_blocks; c += 4) {
        int32_t cb0 = cb_row[c];
        int32_t cb1 = (c + 1 < C_blocks) ? cb_row[c + 1] : -1;
        int32_t cb2 = (c + 2 < C_blocks) ? cb_row[c + 2] : -1;
        int32_t cb3 = (c + 3 < C_blocks) ? cb_row[c + 3] : -1;
        if (cb0 < 0 && cb1 < 0 && cb2 < 0 && cb3 < 0) continue;

        auto load_k = [&](int32_t cb, uint32_t& r0, uint32_t& r2, uint32_t& r0h, uint32_t& r2h) {
            int32_t k_idx = (cb >= 0) ? (cb * 8 + groupID) : -1;
            if (k_idx >= 0 && k_idx < N) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(K + static_cast<int64_t>(k_idx) * 32);
                r0 = kp[tid]; r2 = kp[tid + 4]; r0h = kp[tid + 8]; r2h = kp[tid + 12];
            } else {
                r0 = r2 = r0h = r2h = 0;
            }
        };

        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        load_k(cb0, a0_0, a2_0, a0_1, a2_1);
        load_k(cb1, a1_0, a3_0, a1_1, a3_1);
        float d0, d1, d2, d3;
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, 0.f, 0.f, 0.f, 0.f);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, d0, d1, d2, d3);
        float s0 = relu_mul<ROUND_BF16>(d0, w_even) + relu_mul<ROUND_BF16>(d1, w_odd);
        float s1 = relu_mul<ROUND_BF16>(d2, w_even) + relu_mul<ROUND_BF16>(d3, w_odd);

        load_k(cb2, a0_0, a2_0, a0_1, a2_1);
        load_k(cb3, a1_0, a3_0, a1_1, a3_1);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, 0.f, 0.f, 0.f, 0.f);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, d0, d1, d2, d3);
        float s2 = relu_mul<ROUND_BF16>(d0, w_even) + relu_mul<ROUND_BF16>(d1, w_odd);
        float s3 = relu_mul<ROUND_BF16>(d2, w_even) + relu_mul<ROUND_BF16>(d3, w_odd);

        float u0 = ((tid & 2) ? s2 : s0) + __shfl_xor_sync(0xffffffff, (tid & 2) ? s0 : s2, 2);
        float u1 = ((tid & 2) ? s3 : s1) + __shfl_xor_sync(0xffffffff, (tid & 2) ? s1 : s3, 2);
        float sc = ((tid & 1) ? u1 : u0) + __shfl_xor_sync(0xffffffff, (tid & 1) ? u0 : u1, 1);

        int32_t my_cb = (tid == 0) ? cb0 : (tid == 1) ? cb1 : (tid == 2) ? cb2 : cb3;
        int32_t key_idx = (my_cb >= 0) ? (my_cb * 8 + groupID) : -1;
        bool valid = (key_idx >= ps) && (key_idx <= ne) && (key_idx < N);
        int32_t packed = pack_bf16_score(sc, key_idx, valid);
        if (C_blocks <= 4) {
            best = packed;
        } else {
            warp_topk32_update(best, packed, lane);
        }
    }

    int32_t loc = (best == INT32_MIN) ? -1 : ((0xFFFF - (best & 0xFFFF)) - ps);
    loc = warp_sort32_desc(loc, lane);
    out_idx[static_cast<int64_t>(q) * 32 + lane] = static_cast<int64_t>(loc);
}

// ---------------------------------------------------------------------------
// Kernel 3: Extract compact [T, C] block table from legacy [T, N] bool mask
// ---------------------------------------------------------------------------
__global__ void mask_to_blocks_kernel(
    const bool* __restrict__ mask,
    int32_t* __restrict__ out_blocks,
    int T, int N, int block_size, int C_blocks
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= T) return;
    int NB = (N + block_size - 1) / block_size;
    const bool* row = mask + static_cast<int64_t>(q) * N;
    int32_t* out = out_blocks + static_cast<int64_t>(q) * C_blocks;
    int cnt = 0;
    for (int b = 0; b < NB && cnt < C_blocks; ++b) {
        if (row[b * block_size]) {
            out[cnt++] = b;
        }
    }
    for (; cnt < C_blocks; ++cnt) {
        out[cnt] = -1;
    }
}

// ---------------------------------------------------------------------------
// Kernel 4 & 5: SM120 HMMA.16816.F32 Student Forward & Backward (H=8, D=32, K=32)
// ---------------------------------------------------------------------------
template<bool ROUND_BF16>
__global__ void __launch_bounds__(256) student_fwd_sm120_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ W,
    const int64_t* __restrict__ local_idx,
    const int32_t* __restrict__ pool_start,
    __nv_bfloat16* __restrict__ out,
    int T, int N
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (q >= T) return;

    int ps = pool_start[q];
    int64_t loc = local_idx[static_cast<int64_t>(q) * 32 + lane];
    int32_t g_idx = (loc >= 0) ? static_cast<int32_t>(loc + ps) : -1;

    int groupID = lane >> 2;
    int tid = lane & 3;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(Q + (static_cast<int64_t>(q) * 8 + groupID) * 32);
    uint32_t b0_0 = qp[tid], b1_0 = qp[tid + 4], b0_1 = qp[tid + 8], b1_1 = qp[tid + 12];
    float w_even = __bfloat162float(W[static_cast<int64_t>(q) * 8 + tid * 2 + 0]);
    float w_odd  = __bfloat162float(W[static_cast<int64_t>(q) * 8 + tid * 2 + 1]);

    auto load_k = [&](int32_t k_idx, uint32_t& r0, uint32_t& r2, uint32_t& r0h, uint32_t& r2h) {
        if (k_idx >= 0 && k_idx < N) {
            const uint32_t* kp = reinterpret_cast<const uint32_t*>(K + static_cast<int64_t>(k_idx) * 32);
            r0 = kp[tid]; r2 = kp[tid + 4]; r0h = kp[tid + 8]; r2h = kp[tid + 12];
        } else {
            r0 = r2 = r0h = r2h = 0;
        }
    };

    int32_t g0 = __shfl_sync(0xffffffff, g_idx, groupID);
    int32_t g1 = __shfl_sync(0xffffffff, g_idx, groupID + 8);
    int32_t g2 = __shfl_sync(0xffffffff, g_idx, groupID + 16);
    int32_t g3 = __shfl_sync(0xffffffff, g_idx, groupID + 24);

    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
    load_k(g0, a0_0, a2_0, a0_1, a2_1);
    load_k(g1, a1_0, a3_0, a1_1, a3_1);
    float d0, d1, d2, d3;
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, 0.f, 0.f, 0.f, 0.f);
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, d0, d1, d2, d3);
    float s0 = relu_mul<ROUND_BF16>(d0, w_even) + relu_mul<ROUND_BF16>(d1, w_odd);
    float s1 = relu_mul<ROUND_BF16>(d2, w_even) + relu_mul<ROUND_BF16>(d3, w_odd);

    load_k(g2, a0_0, a2_0, a0_1, a2_1);
    load_k(g3, a1_0, a3_0, a1_1, a3_1);
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, 0.f, 0.f, 0.f, 0.f);
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, d0, d1, d2, d3);
    float s2 = relu_mul<ROUND_BF16>(d0, w_even) + relu_mul<ROUND_BF16>(d1, w_odd);
    float s3 = relu_mul<ROUND_BF16>(d2, w_even) + relu_mul<ROUND_BF16>(d3, w_odd);

    float u0 = ((tid & 2) ? s2 : s0) + __shfl_xor_sync(0xffffffff, (tid & 2) ? s0 : s2, 2);
    float u1 = ((tid & 2) ? s3 : s1) + __shfl_xor_sync(0xffffffff, (tid & 2) ? s1 : s3, 2);
    float sc = ((tid & 1) ? u1 : u0) + __shfl_xor_sync(0xffffffff, (tid & 1) ? u0 : u1, 1);

    int k_out = tid * 8 + groupID;
    int32_t my_g = (tid == 0) ? g0 : (tid == 1) ? g1 : (tid == 2) ? g2 : g3;
    out[static_cast<int64_t>(q) * 32 + k_out] = (my_g >= 0) ? __float2bfloat16(sc) : __float2bfloat16(-INFINITY);
}

template<bool ROUND_BF16>
__global__ void __launch_bounds__(256) student_bwd_sm120_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ W,
    const int64_t* __restrict__ local_idx,
    const int32_t* __restrict__ pool_start,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16* __restrict__ dq,
    float* __restrict__ dk_fp32,
    __nv_bfloat16* __restrict__ dw,
    int T, int N
) {
    constexpr int WARPS = 8;
    __shared__ float smem_ds[WARPS][32][9];
    __shared__ int32_t smem_gidx[WARPS][32];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q = blockIdx.x * WARPS + warp_id;
    if (q >= T) return;

    int ps = pool_start[q];
    int64_t loc = local_idx[static_cast<int64_t>(q) * 32 + lane];
    int32_t g_idx = (loc >= 0) ? static_cast<int32_t>(loc + ps) : -1;
    float go = (g_idx >= 0) ? __bfloat162float(grad_out[static_cast<int64_t>(q) * 32 + lane]) : 0.0f;
    smem_gidx[warp_id][lane] = g_idx;

    int groupID = lane >> 2;
    int tid = lane & 3;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(Q + (static_cast<int64_t>(q) * 8 + groupID) * 32);
    uint32_t b0_0 = qp[tid], b1_0 = qp[tid + 4], b0_1 = qp[tid + 8], b1_1 = qp[tid + 12];
    float w_even = __bfloat162float(W[static_cast<int64_t>(q) * 8 + tid * 2 + 0]);
    float w_odd  = __bfloat162float(W[static_cast<int64_t>(q) * 8 + tid * 2 + 1]);

    auto load_k = [&](int32_t k_idx, uint32_t& r0, uint32_t& r2, uint32_t& r0h, uint32_t& r2h) {
        if (k_idx >= 0 && k_idx < N) {
            const uint32_t* kp = reinterpret_cast<const uint32_t*>(K + static_cast<int64_t>(k_idx) * 32);
            r0 = kp[tid]; r2 = kp[tid + 4]; r0h = kp[tid + 8]; r2h = kp[tid + 12];
        } else {
            r0 = r2 = r0h = r2h = 0;
        }
    };

    float dw_even = 0.0f, dw_odd = 0.0f;
    auto process_dot = [&](float d, float g, float w, float& dw_acc) -> float {
        if constexpr (ROUND_BF16) {
            d = __bfloat162float(__float2bfloat16(d));
        }
        bool pos = d > 0.0f;
        float r = pos ? d : 0.0f;
        float dw_t = g * r;
        if constexpr (ROUND_BF16) dw_t = __bfloat162float(__float2bfloat16(dw_t));
        dw_acc += dw_t;
        if (!pos) return 0.0f;
        float ds = g * w;
        if constexpr (ROUND_BF16) ds = __bfloat162float(__float2bfloat16(ds));
        return ds;
    };

    int32_t g0 = __shfl_sync(0xffffffff, g_idx, groupID);
    int32_t g1 = __shfl_sync(0xffffffff, g_idx, groupID + 8);
    int32_t g2 = __shfl_sync(0xffffffff, g_idx, groupID + 16);
    int32_t g3 = __shfl_sync(0xffffffff, g_idx, groupID + 24);
    float go0 = __shfl_sync(0xffffffff, go, groupID);
    float go1 = __shfl_sync(0xffffffff, go, groupID + 8);
    float go2 = __shfl_sync(0xffffffff, go, groupID + 16);
    float go3 = __shfl_sync(0xffffffff, go, groupID + 24);

    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
    load_k(g0, a0_0, a2_0, a0_1, a2_1);
    load_k(g1, a1_0, a3_0, a1_1, a3_1);
    float d0, d1, d2, d3;
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, 0.f, 0.f, 0.f, 0.f);
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, d0, d1, d2, d3);
    smem_ds[warp_id][groupID][tid * 2 + 0]     = process_dot(d0, go0, w_even, dw_even);
    smem_ds[warp_id][groupID][tid * 2 + 1]     = process_dot(d1, go0, w_odd,  dw_odd);
    smem_ds[warp_id][groupID + 8][tid * 2 + 0] = process_dot(d2, go1, w_even, dw_even);
    smem_ds[warp_id][groupID + 8][tid * 2 + 1] = process_dot(d3, go1, w_odd,  dw_odd);

    load_k(g2, a0_0, a2_0, a0_1, a2_1);
    load_k(g3, a1_0, a3_0, a1_1, a3_1);
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, 0.f, 0.f, 0.f, 0.f);
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, d0, d1, d2, d3);
    smem_ds[warp_id][groupID + 16][tid * 2 + 0] = process_dot(d0, go2, w_even, dw_even);
    smem_ds[warp_id][groupID + 16][tid * 2 + 1] = process_dot(d1, go2, w_odd,  dw_odd);
    smem_ds[warp_id][groupID + 24][tid * 2 + 0] = process_dot(d2, go3, w_even, dw_even);
    smem_ds[warp_id][groupID + 24][tid * 2 + 1] = process_dot(d3, go3, w_odd,  dw_odd);

    dw_even += __shfl_xor_sync(0xffffffff, dw_even, 4);
    dw_even += __shfl_xor_sync(0xffffffff, dw_even, 8);
    dw_even += __shfl_xor_sync(0xffffffff, dw_even, 16);
    dw_odd  += __shfl_xor_sync(0xffffffff, dw_odd, 4);
    dw_odd  += __shfl_xor_sync(0xffffffff, dw_odd, 8);
    dw_odd  += __shfl_xor_sync(0xffffffff, dw_odd, 16);
    if (groupID == 0) {
        dw[static_cast<int64_t>(q) * 8 + tid * 2 + 0] = __float2bfloat16(dw_even);
        dw[static_cast<int64_t>(q) * 8 + tid * 2 + 1] = __float2bfloat16(dw_odd);
    }
    __syncwarp();

    float qh[8];
    float dq_acc[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        qh[h] = __bfloat162float(Q[(static_cast<int64_t>(q) * 8 + h) * 32 + lane]);
        dq_acc[h] = 0.0f;
    }

    for (int k = 0; k < 32; ++k) {
        int32_t gi = smem_gidx[warp_id][k];
        if (gi < 0 || gi >= N) continue;
        float ds0 = smem_ds[warp_id][k][0], ds1 = smem_ds[warp_id][k][1];
        float ds2 = smem_ds[warp_id][k][2], ds3 = smem_ds[warp_id][k][3];
        float ds4 = smem_ds[warp_id][k][4], ds5 = smem_ds[warp_id][k][5];
        float ds6 = smem_ds[warp_id][k][6], ds7 = smem_ds[warp_id][k][7];
        if (ds0 == 0.f && ds1 == 0.f && ds2 == 0.f && ds3 == 0.f &&
            ds4 == 0.f && ds5 == 0.f && ds6 == 0.f && ds7 == 0.f) continue;

        float kv = __bfloat162float(K[static_cast<int64_t>(gi) * 32 + lane]);
        dq_acc[0] += ds0 * kv; dq_acc[1] += ds1 * kv;
        dq_acc[2] += ds2 * kv; dq_acc[3] += ds3 * kv;
        dq_acc[4] += ds4 * kv; dq_acc[5] += ds5 * kv;
        dq_acc[6] += ds6 * kv; dq_acc[7] += ds7 * kv;

        float dsel = ds0 * qh[0] + ds1 * qh[1] + ds2 * qh[2] + ds3 * qh[3]
                   + ds4 * qh[4] + ds5 * qh[5] + ds6 * qh[6] + ds7 * qh[7];
        if constexpr (ROUND_BF16) {
            dsel = __bfloat162float(__float2bfloat16(dsel));
        }
        if (dsel != 0.0f) {
            atomicAdd(&dk_fp32[static_cast<int64_t>(gi) * 32 + lane], dsel);
        }
    }

    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        dq[(static_cast<int64_t>(q) * 8 + h) * 32 + lane] = __float2bfloat16(dq_acc[h]);
    }
}

// ---------------------------------------------------------------------------
// C++ entry points
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> selection_params_cuda(
    torch::Tensor cu_q, torch::Tensor cu_k, int num_tokens, int ratio
) {
    auto ps = torch::empty({num_tokens}, cu_q.options().dtype(torch::kInt32));
    auto ne = torch::empty({num_tokens}, cu_q.options().dtype(torch::kInt32));
    int num_docs = static_cast<int>(cu_q.numel()) - 1;
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = (num_tokens + 255) / 256;
    if (grid > 0) {
        selection_params_kernel<<<grid, 256, 0, stream>>>(
            cu_q.data_ptr<int32_t>(), cu_k.data_ptr<int32_t>(),
            ps.data_ptr<int32_t>(), ne.data_ptr<int32_t>(),
            num_tokens, num_docs, ratio);
    }
    return {ps, ne};
}

std::vector<torch::Tensor> full_sm120(
    torch::Tensor q, torch::Tensor k, torch::Tensor w,
    torch::Tensor ps, torch::Tensor ne,
    int C_blocks, bool round_bf16
) {
    static bool carveout_init = []() {
        cudaFuncSetAttribute(indexer_full_sm120_kernel<true, true, 128, 2, 8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(indexer_full_sm120_kernel<true, false, 128, 2, 8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(indexer_full_sm120_kernel<false, true, 128, 2, 8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(indexer_full_sm120_kernel<false, false, 128, 2, 8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)carveout_init;

    int T = static_cast<int>(q.size(0));
    int N = static_cast<int>(k.size(0));
    auto out_idx = torch::empty({T, 32}, q.options().dtype(torch::kInt64));
    torch::Tensor out_cand;
    int32_t* cand_ptr = nullptr;
    if (C_blocks > 0) {
        out_cand = torch::empty({T, C_blocks}, q.options().dtype(torch::kInt32));
        cand_ptr = out_cand.data_ptr<int32_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = (T + 7) / 8;
    if (grid > 0) {
        auto q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
        auto k_ptr = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
        auto w_ptr = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        auto ps_ptr = ps.data_ptr<int32_t>();
        auto ne_ptr = ne.data_ptr<int32_t>();
        auto idx_ptr = out_idx.data_ptr<int64_t>();
        if (C_blocks > 0) {
            if (round_bf16)
                indexer_full_sm120_kernel<true, true, 128, 2, 8, 1><<<grid, 256, 0, stream>>>(
                    q_ptr, k_ptr, w_ptr, ps_ptr, ne_ptr, idx_ptr, cand_ptr, T, N, C_blocks);
            else
                indexer_full_sm120_kernel<true, false, 128, 2, 8, 1><<<grid, 256, 0, stream>>>(
                    q_ptr, k_ptr, w_ptr, ps_ptr, ne_ptr, idx_ptr, cand_ptr, T, N, C_blocks);
        } else {
            if (round_bf16)
                indexer_full_sm120_kernel<false, true, 128, 2, 8, 1><<<grid, 256, 0, stream>>>(
                    q_ptr, k_ptr, w_ptr, ps_ptr, ne_ptr, idx_ptr, cand_ptr, T, N, C_blocks);
            else
                indexer_full_sm120_kernel<false, false, 128, 2, 8, 1><<<grid, 256, 0, stream>>>(
                    q_ptr, k_ptr, w_ptr, ps_ptr, ne_ptr, idx_ptr, cand_ptr, T, N, C_blocks);
        }
    }
    if (C_blocks > 0) return {out_idx, out_cand};
    return {out_idx};
}

torch::Tensor reindex_sm120(
    torch::Tensor q, torch::Tensor k, torch::Tensor w,
    torch::Tensor cand_blocks, torch::Tensor ps, torch::Tensor ne,
    bool round_bf16
) {
    int T = static_cast<int>(q.size(0));
    int N = static_cast<int>(k.size(0));
    int C = static_cast<int>(cand_blocks.size(1));
    auto out_idx = torch::empty({T, 32}, q.options().dtype(torch::kInt64));
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = (T + 7) / 8;
    if (grid > 0) {
        auto q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
        auto k_ptr = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
        auto w_ptr = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        if (round_bf16) {
            indexer_reindex_sm120_kernel<true><<<grid, 256, 0, stream>>>(
                q_ptr, k_ptr, w_ptr, cand_blocks.data_ptr<int32_t>(),
                ps.data_ptr<int32_t>(), ne.data_ptr<int32_t>(), out_idx.data_ptr<int64_t>(), T, N, C);
        } else {
            indexer_reindex_sm120_kernel<false><<<grid, 256, 0, stream>>>(
                q_ptr, k_ptr, w_ptr, cand_blocks.data_ptr<int32_t>(),
                ps.data_ptr<int32_t>(), ne.data_ptr<int32_t>(), out_idx.data_ptr<int64_t>(), T, N, C);
        }
    }
    return out_idx;
}

torch::Tensor mask_to_blocks_cuda(torch::Tensor mask, int block_size, int C_blocks) {
    int T = static_cast<int>(mask.size(0));
    int N = static_cast<int>(mask.size(1));
    auto out = torch::empty({T, C_blocks}, mask.options().dtype(torch::kInt32));
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = (T + 255) / 256;
    if (grid > 0) {
        mask_to_blocks_kernel<<<grid, 256, 0, stream>>>(
            mask.data_ptr<bool>(), out.data_ptr<int32_t>(), T, N, block_size, C_blocks);
    }
    return out;
}

torch::Tensor student_fwd_sm120(
    torch::Tensor q, torch::Tensor k, torch::Tensor w,
    torch::Tensor local_idx, torch::Tensor ps, bool round_bf16
) {
    int T = static_cast<int>(q.size(0));
    int N = static_cast<int>(k.size(0));
    auto out = torch::empty({T, 32}, q.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = (T + 7) / 8;
    if (grid > 0) {
        auto q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
        auto k_ptr = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
        auto w_ptr = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        auto out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        if (round_bf16) {
            student_fwd_sm120_kernel<true><<<grid, 256, 0, stream>>>(
                q_ptr, k_ptr, w_ptr, local_idx.data_ptr<int64_t>(), ps.data_ptr<int32_t>(), out_ptr, T, N);
        } else {
            student_fwd_sm120_kernel<false><<<grid, 256, 0, stream>>>(
                q_ptr, k_ptr, w_ptr, local_idx.data_ptr<int64_t>(), ps.data_ptr<int32_t>(), out_ptr, T, N);
        }
    }
    return out;
}

std::vector<torch::Tensor> student_bwd_sm120(
    torch::Tensor q, torch::Tensor k, torch::Tensor w,
    torch::Tensor local_idx, torch::Tensor ps, torch::Tensor grad_out, bool round_bf16
) {
    int T = static_cast<int>(q.size(0));
    int N = static_cast<int>(k.size(0));
    auto dq = torch::empty_like(q);
    auto dw = torch::empty_like(w);
    auto dk_fp32 = torch::zeros({N, 32}, q.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = (T + 7) / 8;
    if (grid > 0) {
        auto q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
        auto k_ptr = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
        auto w_ptr = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        auto g_ptr = reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr<at::BFloat16>());
        auto dq_ptr = reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>());
        auto dw_ptr = reinterpret_cast<__nv_bfloat16*>(dw.data_ptr<at::BFloat16>());
        if (round_bf16) {
            student_bwd_sm120_kernel<true><<<grid, 256, 0, stream>>>(
                q_ptr, k_ptr, w_ptr, local_idx.data_ptr<int64_t>(), ps.data_ptr<int32_t>(),
                g_ptr, dq_ptr, dk_fp32.data_ptr<float>(), dw_ptr, T, N);
        } else {
            student_bwd_sm120_kernel<false><<<grid, 256, 0, stream>>>(
                q_ptr, k_ptr, w_ptr, local_idx.data_ptr<int64_t>(), ps.data_ptr<int32_t>(),
                g_ptr, dq_ptr, dk_fp32.data_ptr<float>(), dw_ptr, T, N);
        }
    }
    return {dq, dk_fp32, dw};
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> selection_params_cuda(torch::Tensor cu_q, torch::Tensor cu_k, int num_tokens, int ratio);
std::vector<torch::Tensor> full_sm120(torch::Tensor q, torch::Tensor k, torch::Tensor w, torch::Tensor ps, torch::Tensor ne, int C_blocks, bool round_bf16);
torch::Tensor reindex_sm120(torch::Tensor q, torch::Tensor k, torch::Tensor w, torch::Tensor cand_blocks, torch::Tensor ps, torch::Tensor ne, bool round_bf16);
torch::Tensor mask_to_blocks_cuda(torch::Tensor mask, int block_size, int C_blocks);
torch::Tensor student_fwd_sm120(torch::Tensor q, torch::Tensor k, torch::Tensor w, torch::Tensor local_idx, torch::Tensor ps, bool round_bf16);
std::vector<torch::Tensor> student_bwd_sm120(torch::Tensor q, torch::Tensor k, torch::Tensor w, torch::Tensor local_idx, torch::Tensor ps, torch::Tensor grad_out, bool round_bf16);
"""

_EXT = None


def _get_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load_inline

    sig = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    cache_root = os.environ.get(
        "INDEXER_TC_CACHE_DIR",
        os.path.join(os.environ.get("TRITON_CACHE_DIR", os.environ.get("TMPDIR", "/tmp")), "indexer_tc_ext"),
    )
    build_dir = os.path.join(cache_root, f"v41_idx_tc_{sig}")
    os.makedirs(build_dir, exist_ok=True)
    cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (12, 0)
    arch = f"sm_{cap[0]}{cap[1]}a" if cap[0] >= 9 else f"sm_{cap[0]}{cap[1]}"
    _EXT = load_inline(
        name=f"v41_idx_tc_{sig}",
        cpp_sources=_CPP_SRC,
        cuda_sources=_CUDA_SRC,
        functions=[
            "selection_params_cuda",
            "full_sm120",
            "reindex_sm120",
            "mask_to_blocks_cuda",
            "student_fwd_sm120",
            "student_bwd_sm120",
        ],
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT


# ---------------------------------------------------------------------------
# General Triton TC kernels (arbitrary H, D, K, N, C, fp32/bf16, zero [T, N])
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
def _triton_full_tc_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    ps_ptr,
    ne_ptr,
    out_idx_ptr,
    bmax_ptr,
    T,
    N,
    NB,
    K_OUT,
    H: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    BN: tl.constexpr,
    KEEP: tl.constexpr,
    BLK_SZ: tl.constexpr,
    WRITE_BMAX: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """General Triton Tensor-Core online Top-K kernel (1 query/CTA, arbitrary H/D/K/N)."""
    num_pid = tl.num_programs(0)
    t = num_pid - 1 - tl.program_id(0)
    ps = tl.load(ps_ptr + t).to(tl.int32)
    ne = tl.load(ne_ptr + t).to(tl.int32)
    offs_k = tl.arange(0, KEEP)
    if ne < ps:
        tl.store(out_idx_ptr + t * K_OUT + offs_k, tl.full([KEEP], -1, dtype=tl.int64), mask=offs_k < K_OUT)
        if WRITE_BMAX:
            for b0 in range(0, NB, BN):
                ob = b0 + tl.arange(0, BN)
                tl.store(bmax_ptr + t * NB + ob, tl.full([BN], float("-inf"), dtype=tl.float32), mask=ob < NB)
        return

    offs_h = tl.arange(0, BH)
    offs_d = tl.arange(0, BD)
    h_mask = offs_h < H
    d_mask = offs_d < D
    q = tl.load(
        q_ptr + (t * H + offs_h[:, None]).to(tl.int64) * D + offs_d[None, :],
        mask=h_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    w = tl.load(w_ptr + t * H + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    qt = tl.trans(q)

    SENTINEL: tl.constexpr = -9223372036854775808
    best = tl.full([KEEP], SENTINEL, dtype=tl.int64)

    nb_start = ps // BN
    nb_end = tl.minimum(ne, N - 1) // BN + 1

    if WRITE_BMAX:
        # Fill blocks outside [nb_start*BN/BLK_SZ, nb_end*BN/BLK_SZ) with -inf
        b_lo = (nb_start * BN) // BLK_SZ
        b_hi = tl.minimum((nb_end * BN + BLK_SZ - 1) // BLK_SZ, NB)
        for b0 in range(0, b_lo, BN):
            ob = b0 + tl.arange(0, BN)
            tl.store(bmax_ptr + t * NB + ob, tl.full([BN], float("-inf"), dtype=tl.float32), mask=ob < b_lo)
        for b0 in range(b_hi, NB, BN):
            ob = b0 + tl.arange(0, BN)
            tl.store(bmax_ptr + t * NB + ob, tl.full([BN], float("-inf"), dtype=tl.float32), mask=ob < NB)

    for nb in range(nb_start, nb_end):
        offs_n = nb * BN + tl.arange(0, BN)
        n_mask = offs_n < N
        k_tile = tl.load(
            k_ptr + offs_n[:, None].to(tl.int64) * D + offs_d[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        if IS_FP32:
            dots = tl.dot(k_tile, qt, out_dtype=tl.float32, input_precision="ieee")
        else:
            dots = tl.dot(k_tile, qt, out_dtype=tl.float32)  # [BN, BH]
        if ROUND_BF16:
            dots = dots.to(tl.bfloat16).to(tl.float32)
        rel = tl.maximum(dots, 0.0)
        prod = rel * w[None, :]
        if ROUND_BF16:
            prod = prod.to(tl.bfloat16).to(tl.float32)
        scores = tl.sum(prod, axis=1)
        if ROUND_BF16:
            scores = scores.to(tl.bfloat16).to(tl.float32)
        vis = (offs_n >= ps) & (offs_n <= ne) & n_mask
        s_vis = tl.where(vis, scores, float("-inf"))

        if WRITE_BMAX:
            BLOCKS_PER_TILE: tl.constexpr = BN // BLK_SZ
            bmax = tl.max(tl.reshape(s_vis, (BLOCKS_PER_TILE, BLK_SZ)), axis=1)
            ob = nb * BLOCKS_PER_TILE + tl.arange(0, BLOCKS_PER_TILE)
            last_b = ne // BLK_SZ
            bmax = tl.where(ob == last_b, float("inf"), bmax)
            tl.store(bmax_ptr + t * NB + ob, bmax, mask=ob < NB)

        s_clean = tl.where(scores == 0.0, 0.0, scores)
        bits = s_clean.to(tl.int32, bitcast=True)
        ord32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        packed = (ord32.to(tl.int64) << 32) | (0xFFFFFFFF - offs_n.to(tl.int64))
        packed = tl.where(vis, packed, SENTINEL)
        tile_top = tl.topk(packed, KEEP, descending=True)
        merged = tl.maximum(best, tl.flip(tile_top))
        best = tl.bitonic_merge(merged, descending=True)

    idx = (0xFFFFFFFF - (best & 0xFFFFFFFF)).to(tl.int32)
    loc = tl.where(best == SENTINEL, -1, idx - ps)
    loc_sorted = tl.sort(loc, descending=True)
    tl.store(out_idx_ptr + t * K_OUT + offs_k, loc_sorted.to(tl.int64), mask=offs_k < K_OUT)


@triton.jit
def _triton_reindex_tc_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    cand_ptr,
    ps_ptr,
    ne_ptr,
    out_idx_ptr,
    T,
    N,
    C_BLOCKS,
    K_OUT,
    H: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    BLK_SZ: tl.constexpr,
    BLOCKS_PER_STEP: tl.constexpr,
    KEEP: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """General Triton Tensor-Core REINDEX kernel over only C candidate blocks."""
    t = tl.program_id(0)
    ps = tl.load(ps_ptr + t).to(tl.int32)
    ne = tl.load(ne_ptr + t).to(tl.int32)
    offs_k = tl.arange(0, KEEP)
    if ne < ps:
        tl.store(out_idx_ptr + t * K_OUT + offs_k, tl.full([KEEP], -1, dtype=tl.int64), mask=offs_k < K_OUT)
        return

    offs_h = tl.arange(0, BH)
    offs_d = tl.arange(0, BD)
    h_mask = offs_h < H
    d_mask = offs_d < D
    q = tl.load(
        q_ptr + (t * H + offs_h[:, None]).to(tl.int64) * D + offs_d[None, :],
        mask=h_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    w = tl.load(w_ptr + t * H + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    qt = tl.trans(q)

    BN: tl.constexpr = BLOCKS_PER_STEP * BLK_SZ
    SENTINEL: tl.constexpr = -9223372036854775808
    best = tl.full([KEEP], SENTINEL, dtype=tl.int64)
    offs_step = tl.arange(0, BLOCKS_PER_STEP)
    offs_in = tl.arange(0, BLK_SZ)

    for c0 in range(0, C_BLOCKS, BLOCKS_PER_STEP):
        cb = tl.load(cand_ptr + t * C_BLOCKS + c0 + offs_step, mask=(c0 + offs_step) < C_BLOCKS, other=-1).to(tl.int32)
        key_2d = cb[:, None] * BLK_SZ + offs_in[None, :]  # [BLOCKS_PER_STEP, BLK_SZ]
        key_1d = tl.reshape(key_2d, (BN,))
        cb_valid = tl.reshape(tl.broadcast_to((cb >= 0)[:, None], (BLOCKS_PER_STEP, BLK_SZ)), (BN,))
        vis = cb_valid & (key_1d >= ps) & (key_1d <= ne) & (key_1d < N)
        safe_k = tl.where(vis, key_1d, 0)
        k_tile = tl.load(
            k_ptr + safe_k[:, None].to(tl.int64) * D + offs_d[None, :],
            mask=vis[:, None] & d_mask[None, :],
            other=0.0,
        )
        if IS_FP32:
            dots = tl.dot(k_tile, qt, out_dtype=tl.float32, input_precision="ieee")
        else:
            dots = tl.dot(k_tile, qt, out_dtype=tl.float32)
        if ROUND_BF16:
            dots = dots.to(tl.bfloat16).to(tl.float32)
        rel = tl.maximum(dots, 0.0)
        prod = rel * w[None, :]
        if ROUND_BF16:
            prod = prod.to(tl.bfloat16).to(tl.float32)
        scores = tl.sum(prod, axis=1)
        if ROUND_BF16:
            scores = scores.to(tl.bfloat16).to(tl.float32)

        s_clean = tl.where(scores == 0.0, 0.0, scores)
        bits = s_clean.to(tl.int32, bitcast=True)
        ord32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        packed = (ord32.to(tl.int64) << 32) | (0xFFFFFFFF - key_1d.to(tl.int64))
        packed = tl.where(vis, packed, SENTINEL)
        tile_top = tl.topk(packed, KEEP, descending=True)
        merged = tl.maximum(best, tl.flip(tile_top))
        best = tl.bitonic_merge(merged, descending=True)

    idx = (0xFFFFFFFF - (best & 0xFFFFFFFF)).to(tl.int32)
    loc = tl.where(best == SENTINEL, -1, idx - ps)
    loc_sorted = tl.sort(loc, descending=True)
    tl.store(out_idx_ptr + t * K_OUT + offs_k, loc_sorted.to(tl.int64), mask=offs_k < K_OUT)


@triton.jit
def _student_fwd_triton_kernel(
    q_ptr, k_ptr, w_ptr, idx_ptr, pool_ptr, out_ptr,
    K, H: tl.constexpr, D: tl.constexpr, BLOCK_K: tl.constexpr, ROUND: tl.constexpr,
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
    keys = tl.load(k_ptr + gather[:, None].to(tl.int64) * D + offs_d[None, :], mask=load_mask, other=0.0).to(tl.float32)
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
def _student_bwd_triton_kernel(
    q_ptr, k_ptr, w_ptr, idx_ptr, pool_ptr, grad_out_ptr, dq_ptr, dk_ptr, dw_ptr,
    K, H: tl.constexpr, D: tl.constexpr, BLOCK_K: tl.constexpr, ROUND: tl.constexpr,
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
    keys = tl.load(k_ptr + gather[:, None].to(tl.int64) * D + offs_d[None, :], mask=load_mask, other=0.0).to(tl.float32)
    dsel = tl.zeros([BLOCK_K, D], dtype=tl.float32)
    for h in tl.static_range(H):
        q_h = tl.load(q_ptr + t * (H * D) + h * D + offs_d).to(tl.float32)
        w_h = tl.load(w_ptr + t * H + h).to(tl.float32)
        dot = tl.sum(keys * q_h[None, :], axis=1)
        if ROUND:
            dot = dot.to(tl.bfloat16).to(tl.float32)
        relu_mask = dot > 0.0
        d_relu = (g_out * w_h).to(tl.bfloat16).to(tl.float32) if ROUND else (g_out * w_h)
        d_score = tl.where(relu_mask, d_relu, 0.0)
        dq_h = tl.sum(d_score[:, None] * keys, axis=0)
        if ROUND:
            dq_h = dq_h.to(tl.bfloat16).to(tl.float32)
        tl.store(dq_ptr + t * (H * D) + h * D + offs_d, dq_h.to(dq_ptr.dtype.element_ty))
        dsel += d_score[:, None] * q_h[None, :]
        relu = tl.maximum(dot, 0.0)
        dw_term = (g_out * relu).to(tl.bfloat16).to(tl.float32) if ROUND else (g_out * relu)
        tl.store(dw_ptr + t * H + h, tl.sum(dw_term).to(dw_ptr.dtype.element_ty))
    if ROUND:
        dsel = dsel.to(tl.bfloat16).to(tl.float32)
    dk_offs = gather[:, None].to(tl.int64) * D + offs_d[None, :]
    dk_mask = valid[:, None] & (offs_d[None, :] < D)
    tl.atomic_add(dk_ptr + dk_offs, dsel, mask=dk_mask)


# ---------------------------------------------------------------------------
# Derived metadata & candidate-table helpers
# ---------------------------------------------------------------------------


def _compressed_pool_start(cu_seqlens: torch.Tensor, ratio: int, num_tokens: int) -> torch.Tensor:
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
    """Single-kernel document visibility intervals ``(pool_start_L1, newest_L1, newest_valid_L1)``."""
    cached = _cache_get("sel_params_tc", cu_seqlens, cu_seqlens_k, ratio, num_tokens)
    if cached is not None:
        return cached
    ext = _get_ext()
    cu_q = cu_seqlens.to(torch.int32).contiguous()
    cu_k = cu_seqlens_k.to(torch.int32).contiguous()
    ps_1d, ne_1d = ext.selection_params_cuda(cu_q, cu_k, int(num_tokens), int(ratio))
    ps = ps_1d.unsqueeze(-1)
    ne = ne_1d.unsqueeze(-1)
    nv = ne >= ps
    result = (ps, ne, nv)
    _cache_put("sel_params_tc", cu_seqlens, cu_seqlens_k, (ratio, num_tokens), result)
    return result


def candidate_blocks_to_mask(cand_blocks_TC: torch.Tensor, num_cmp: int, block_size: int) -> torch.Tensor:
    """Expand compact ``[T, C]`` int32 block table to reference boolean mask ``[T, N]``."""
    T = cand_blocks_TC.size(0)
    num_blocks = (num_cmp + block_size - 1) // block_size
    keep = torch.zeros((T, num_blocks), dtype=torch.bool, device=cand_blocks_TC.device)
    valid = cand_blocks_TC >= 0
    safe = cand_blocks_TC.clamp(0, max(num_blocks - 1, 0)).to(torch.int64)
    keep.scatter_(1, safe, valid)
    return keep.repeat_interleave(block_size, dim=1)[:, :num_cmp]


def mask_to_candidate_blocks(
    cand_mask_TN: torch.Tensor,
    *,
    block_size: int,
    candidate_topk_blocks: int,
) -> torch.Tensor:
    """Extract compact ``[T, C]`` int32 block table from a ``[T, N]`` boolean mask (zero sync)."""
    ext = _get_ext()
    return ext.mask_to_blocks_cuda(cand_mask_TN.contiguous(), int(block_size), int(candidate_topk_blocks))


# ---------------------------------------------------------------------------
# Public standalone ops
# ---------------------------------------------------------------------------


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
    pad_ptr = padding_mask_T.contiguous() if padding_mask_T is not None else p
    _teacher_kernel[(T,)](
        q_c, k_c, idx_c, pool_start, lse_c, pad_ptr, p,
        K, float(softmax_scale),
        H=H, D=D, BLOCK_K=_pow2_ge(K), HAS_PAD=padding_mask_T is not None,
        num_warps=4,
    )
    return p


def inner_select_tc(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    weights: torch.Tensor,
    pool_start_L1: torch.Tensor,
    newest_L1: torch.Tensor,
    *,
    topk: int,
    candidate_topk_blocks: int = -1,
    candidate_block_size: int = -1,
    round_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused SM120 Tensor-Core FULL selection (no ``[T, N]`` HBM materialization).

    Returns ``(topk_indices_BLK, cand_blocks_TC)`` where ``topk_indices_BLK`` is
    int64 ``[T, min(topk, N)]`` sorted descending in document-local coordinates
    (``-1`` for unused slots), and ``cand_blocks_TC`` is ``None`` when
    ``candidate_topk_blocks <= 0`` or compact int32 ``[T, C]`` block indices
    (``-1`` for unused blocks) when pooling is enabled.
    """
    if not idx_q.is_cuda:
        raise ValueError("inner_select_tc requires CUDA tensors")
    T, H, D = idx_q.shape
    N = idx_k.size(0)
    k_out = min(int(topk), N)
    has_pool = candidate_topk_blocks > 0
    if k_out == 0 or T == 0:
        empty_idx = torch.empty((T, k_out), dtype=torch.int64, device=idx_q.device)
        empty_cand = (
            torch.full((T, candidate_topk_blocks), -1, dtype=torch.int32, device=idx_q.device)
            if has_pool
            else None
        )
        return empty_idx, empty_cand

    q_c = idx_q.contiguous()
    k_c = idx_k.contiguous()
    w_c = weights.contiguous()
    ps32 = pool_start_L1.reshape(-1).to(torch.int32).contiguous()
    ne32 = newest_L1.reshape(-1).to(torch.int32).contiguous()

    use_sm120_fast = (
        q_c.dtype == torch.bfloat16
        and k_c.dtype == torch.bfloat16
        and w_c.dtype == torch.bfloat16
        and H == 8
        and D == 32
        and k_out <= 32
        and N <= 65535
        and (not has_pool or (candidate_block_size == 8 and 1 <= candidate_topk_blocks <= 32))
    )
    if use_sm120_fast:
        ext = _get_ext()
        res = ext.full_sm120(
            q_c, k_c, w_c, ps32, ne32,
            int(candidate_topk_blocks) if has_pool else -1,
            bool(round_bf16),
        )
        idx_out = res[0] if k_out == 32 else res[0][:, :k_out].contiguous()
        cand_out = res[1] if has_pool else None
        return idx_out, cand_out

    # General Triton Tensor-Core path (arbitrary H, D, K, N, C, fp32/bf16)
    bh = max(16, _pow2_ge(H))
    bd = max(16, _pow2_ge(D))
    keep = max(32, _pow2_ge(k_out))
    blk_sz = int(candidate_block_size) if has_pool else 8
    bn = max(64, keep, blk_sz)
    while bn < 128 and bn < keep:
        bn *= 2
    nb = (N + blk_sz - 1) // blk_sz if has_pool else 1
    out_idx = torch.empty((T, k_out), dtype=torch.int64, device=q_c.device)
    bmax = torch.empty((T, nb), dtype=torch.float32, device=q_c.device) if has_pool else out_idx
    _triton_full_tc_kernel[(T,)](
        q_c, k_c, w_c, ps32, ne32, out_idx, bmax,
        T, N, nb, k_out,
        H=H, D=D, BH=bh, BD=bd, BN=bn, KEEP=keep, BLK_SZ=blk_sz,
        WRITE_BMAX=has_pool,
        ROUND_BF16=(round_bf16 and q_c.dtype == torch.bfloat16 and w_c.dtype == torch.bfloat16),
        IS_FP32=(q_c.dtype == torch.float32),
        num_warps=4, num_stages=2,
    )
    cand_out = None
    if has_pool:
        c_keep = min(int(candidate_topk_blocks), nb)
        top_b = bmax.topk(c_keep, dim=-1)
        cand_blocks = torch.where(top_b.values > float("-inf"), top_b.indices.to(torch.int32), -1)
        if c_keep < candidate_topk_blocks:
            cand_blocks = F.pad(cand_blocks, (0, candidate_topk_blocks - c_keep), value=-1)
        cand_out = cand_blocks.contiguous()
    return out_idx, cand_out


def inner_reindex_tc(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    weights: torch.Tensor,
    candidates_BL1C: torch.Tensor,
    pool_start_L1: torch.Tensor,
    newest_L1: torch.Tensor,
    *,
    topk: int,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    round_bf16: bool = True,
) -> torch.Tensor:
    """Fused SM120 Tensor-Core REINDEX over only the ``C`` candidate blocks (zero ``[T, N]``)."""
    if not idx_q.is_cuda:
        raise ValueError("inner_reindex_tc requires CUDA tensors")
    T, H, D = idx_q.shape
    N = idx_k.size(0)
    k_out = min(int(topk), N)
    if k_out == 0 or T == 0:
        return torch.empty((T, k_out), dtype=torch.int64, device=idx_q.device)

    if candidates_BL1C.dtype == torch.bool:
        cand_blocks = mask_to_candidate_blocks(
            candidates_BL1C,
            block_size=candidate_block_size,
            candidate_topk_blocks=candidate_topk_blocks,
        )
    else:
        cand_blocks = candidates_BL1C.to(torch.int32).contiguous()

    q_c = idx_q.contiguous()
    k_c = idx_k.contiguous()
    w_c = weights.contiguous()
    ps32 = pool_start_L1.reshape(-1).to(torch.int32).contiguous()
    ne32 = newest_L1.reshape(-1).to(torch.int32).contiguous()

    use_sm120_fast = (
        q_c.dtype == torch.bfloat16
        and k_c.dtype == torch.bfloat16
        and w_c.dtype == torch.bfloat16
        and H == 8
        and D == 32
        and k_out <= 32
        and N <= 65535
        and candidate_block_size == 8
    )
    if use_sm120_fast:
        ext = _get_ext()
        idx_out = ext.reindex_sm120(q_c, k_c, w_c, cand_blocks, ps32, ne32, bool(round_bf16))
        return idx_out if k_out == 32 else idx_out[:, :k_out].contiguous()

    # General Triton Tensor-Core REINDEX path
    bh = max(16, _pow2_ge(H))
    bd = max(16, _pow2_ge(D))
    keep = max(32, _pow2_ge(k_out))
    blk_sz = int(candidate_block_size)
    blocks_per_step = max(1, keep // blk_sz)
    while blocks_per_step * blk_sz < keep:
        blocks_per_step *= 2
    out_idx = torch.empty((T, k_out), dtype=torch.int64, device=q_c.device)
    _triton_reindex_tc_kernel[(T,)](
        q_c, k_c, w_c, cand_blocks, ps32, ne32, out_idx,
        T, N, cand_blocks.size(1), k_out,
        H=H, D=D, BH=bh, BD=bd, BLK_SZ=blk_sz,
        BLOCKS_PER_STEP=blocks_per_step, KEEP=keep,
        ROUND_BF16=(round_bf16 and q_c.dtype == torch.bfloat16 and w_c.dtype == torch.bfloat16),
        IS_FP32=(q_c.dtype == torch.float32),
        num_warps=4, num_stages=2,
    )
    return out_idx


class _StudentLogitsTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, idx_q, idx_k, weights, local_BLK, pool_start_L1):
        q = idx_q.contiguous()
        k = idx_k.contiguous()
        w = weights.contiguous()
        local = local_BLK.to(torch.int64).contiguous()
        ps32 = pool_start_L1.reshape(-1).to(torch.int32).contiguous()
        T, H, D = q.shape
        K = local.size(1)
        round_bf16 = q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
        use_sm120 = round_bf16 and H == 8 and D == 32 and K == 32 and q.is_cuda
        if use_sm120:
            ext = _get_ext()
            out = ext.student_fwd_sm120(q, k, w, local, ps32, True)
        else:
            out = torch.empty((T, K), dtype=q.dtype, device=q.device)
            _student_fwd_triton_kernel[(T,)](
                q, k, w, local, ps32, out,
                K, H=H, D=D, BLOCK_K=_pow2_ge(K), ROUND=round_bf16, num_warps=4,
            )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q, k, w, local, ps32)
        ctx.round_bf16 = round_bf16
        ctx.use_sm120 = use_sm120
        ctx.input_dtypes = (idx_q.dtype, idx_k.dtype, weights.dtype)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, w, local, ps32 = ctx.saved_tensors
        T, H, D = q.shape
        K = local.size(1)
        g = grad_out.contiguous()
        if ctx.use_sm120 and g.dtype == torch.bfloat16:
            ext = _get_ext()
            dq, dk_fp32, dw = ext.student_bwd_sm120(q, k, w, local, ps32, g, True)
        else:
            dq = torch.empty_like(q)
            dw = torch.empty_like(w)
            dk_fp32 = torch.zeros((k.size(0), D), dtype=torch.float32, device=k.device)
            _student_bwd_triton_kernel[(T,)](
                q, k, w, local, ps32, g, dq, dk_fp32, dw,
                K, H=H, D=D, BLOCK_K=_pow2_ge(K), ROUND=ctx.round_bf16, num_warps=4,
            )
        dk = dk_fp32.to(ctx.input_dtypes[1])
        return dq, dk, dw, None, None


def student_logits_tc(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    weights: torch.Tensor,
    local_BLK: torch.Tensor,
    pool_start_L1: torch.Tensor,
) -> torch.Tensor:
    """Fused SM120 Tensor-Core differentiable student logits at the document-local picks."""
    return _StudentLogitsTC.apply(idx_q, idx_k, weights, local_BLK, pool_start_L1)


# ---------------------------------------------------------------------------
# Monkeypatch installation / restoration
# ---------------------------------------------------------------------------
_ORIG: dict = {}


def _install_teacher(loss_cls) -> None:
    original = loss_cls._teacher
    if getattr(original, "_tile_indexer_tc", False):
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

    _teacher._tile_indexer_tc = True
    loss_cls._teacher = _teacher


def _install_inner(indexer_mod) -> None:
    inner_cls = indexer_mod.InnerIndexer
    original_forward = inner_cls.forward
    if getattr(original_forward, "_tile_indexer_tc", False):
        return
    original_student = indexer_mod._student_logits
    _ORIG["inner_forward"] = original_forward
    _ORIG["student_logits"] = original_student

    def _student_logits_patch(idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, local_BLK, cu_seqlens, cu_seqlens_k):
        if not (idx_q_BLHiDi.is_cuda and _is_pow2(idx_q_BLHiDi.size(-1)) and local_BLK.size(1) > 0):
            return original_student(
                idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, local_BLK, cu_seqlens, cu_seqlens_k
            )
        pool_start_L1, _, _ = selection_params_tile(
            cu_seqlens, cu_seqlens_k, num_tokens=idx_q_BLHiDi.size(0), ratio=1
        )
        return student_logits_tc(idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, local_BLK, pool_start_L1)

    _student_logits_patch._tile_indexer_tc = True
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
        pool_start_L1, newest_L1, _ = selection_params_tile(
            cu_seqlens, cu_seqlens_k, num_tokens=T, ratio=self.compress_ratio
        )
        with torch.no_grad():
            if self.mode is indexer_mod.REINDEX and self.has_candidate_pool:
                assert candidates_BL1C is not None, (
                    "A Reindex Mode indexer with candidate_topk_blocks set searches the "
                    "pool the candidate source built, which no preceding layer produced."
                )
                topk_indices_BLK = inner_reindex_tc(
                    idx_q_BLHiDi,
                    idx_k_BNDi,
                    weights_BLHi,
                    candidates_BL1C,
                    pool_start_L1,
                    newest_L1,
                    topk=self.index_topk,
                    candidate_topk_blocks=self.candidate_topk_blocks,
                    candidate_block_size=self.candidate_block_size,
                )
            else:
                want_pool = self.mode is indexer_mod.FULL and self.has_candidate_pool
                topk_indices_BLK, new_cand = inner_select_tc(
                    idx_q_BLHiDi,
                    idx_k_BNDi,
                    weights_BLHi,
                    pool_start_L1,
                    newest_L1,
                    topk=self.index_topk,
                    candidate_topk_blocks=self.candidate_topk_blocks if want_pool else -1,
                    candidate_block_size=self.candidate_block_size if want_pool else -1,
                )
                if want_pool:
                    candidates_BL1C = new_cand

        topk_scores_BLK = student_logits_tc(
            idx_q_BLHiDi, idx_k_BNDi, weights_BLHi, topk_indices_BLK, pool_start_L1
        )
        return topk_indices_BLK, topk_scores_BLK, candidates_BL1C

    _forward._tile_indexer_tc = True
    inner_cls.forward = _forward


def install_v41_tile_indexer_tc(*, tile_teacher: bool = True, tile_inner: bool = True) -> None:
    """Install the SM120 Tensor-Core V4.1 indexer kernels as monkeypatches (idempotent)."""
    if tile_teacher:
        from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

        _install_teacher(SparseIndexerLoss)
    if tile_inner:
        from torchtitan_npu.models.deepseek_v4_1 import indexer as indexer_mod

        _install_inner(indexer_mod)


def uninstall_v41_tile_indexer_tc() -> None:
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

"""DKA Mega-Dataflow MoE for DeepSeek-V4.1 on SM120 (Blackwell).

Eliminates the per-layer ``topk(N)`` radix sort, ``searchsorted``, 6x ``index_copy_``,
6x ``index_select``/``gather``, unfused SwiGLU/weighting/scatter_add kernels, AND
DeepGEMM ``k_grouped``'s 4x ``transpose_copy`` kernels:

1. Multi-SM O(N) deterministic stable counting-sort + DeepGEMM psum metadata
   planner + fused slot assignment & 128-bit warp-vectorized scatter
   (``x_TD -> x_pad`` directly into DeepGEMM's aligned psum layout, with
   on-the-fly fp32->bf16 cast) — static shapes, zero host sync, zero atomics,
   CUDA-Graph-safe.
2. Padded-resident ``w13 -> fused LimitedSwiGLU(+pre-W2 weighting) -> w2`` where
   padding rows are skipped via ``slot_to_tk[s] < 0``.
3. Atomic-free 100% deterministic gather-sum unpermute for both forward
   ``combine`` (``y_pad -> out_TD``) and backward ``dX`` (``dx_pad -> grad_x_TD``).
4. Custom zero-transpose SM120 PTX ``mma.m16n8k16`` + ``cp.async`` +
   ``ldmatrix.x4.trans`` K-grouped BF16 TN GEMM for ``dW13`` and ``dW2`` that
   reads row-major ``[mpad, M]`` / ``[mpad, N]`` directly (0 transpose kernels,
   0 padding reads, direct fp32/bf16 output, 100% bitwise deterministic).
5. Saved padded activations (``x_pad``, ``gate_up_pad``, ``h_pad``) so backward
   executes ZERO ``index_copy_`` and ZERO ``searchsorted``.

Public API
----------
``MoEMegaFunction.apply(...)`` / ``moe_mega_forward(...)``
    Autograd-enabled mega-dataflow routed MoE forward + backward.
``install_v41_moe_mega(align: int | None = None)``
    Monkeypatches ``RoutedExperts.forward`` (and torchtitan-npu's
    ``_RouterScoreAbsorbingRoutedExperts.forward`` when loaded).
"""

from __future__ import annotations

import hashlib
import os
import tempfile

import torch
import deep_gemm
from torch.utils.cpp_extension import load_inline

ALIGN = int(os.environ.get("V41_DG_ALIGN", "128"))
OVERLAP_STREAMS = os.environ.get("V41_MOE_MEGA_OVERLAP", "1") == "1"

_EXT = None
_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}


def _get_side_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    st = _SIDE_STREAMS.get(idx)
    if st is None:
        st = torch.cuda.Stream(device=device)
        _SIDE_STREAMS[idx] = st
    return st

# Pure CUDA device kernels (zero Torch/ATen headers; bare pointers + scalars only).
_CUDA_KERNEL_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace v41_moe_mega {

__device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_float(float x) { return x; }

template <typename T>
__device__ __forceinline__ T from_float(float x);
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}
template <>
__device__ __forceinline__ float from_float<float>(float x) {
    return x;
}

__device__ __forceinline__ uint32_t cvta_smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// 1. Multi-SM O(N) Deterministic Stable Counting Sort + Psum Metadata Planner
//    + Fused Assign-Slots & 128-bit Vectorized Scatter (x_TD -> x_pad)
// ============================================================================

// Pass 1A: 256 elements per block across num_chunks = ceil(N/256) blocks in parallel.
// Computes chunk_counts[num_chunks, E] and per-element stable local_rank[N] (uint8_t).
template <typename index_t, int E_STATIC>
__global__ void moe_count_chunks_fast_kernel(
    const index_t* __restrict__ ids,
    int32_t* __restrict__ chunk_counts,
    uint8_t* __restrict__ local_rank,
    int N,
    int E_arg
) {
    constexpr int NUM_WARPS = 8;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int E = (E_STATIC > 0) ? E_STATIC : E_arg;
    const int idx = b * 256 + tid;
    const int e = (idx < N) ? static_cast<int>(ids[idx]) : -1;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    __shared__ uint16_t smem_wcnt[32][NUM_WARPS];
    __shared__ uint16_t smem_wpref[32][NUM_WARPS];

    uint8_t intra_rank = 0;
    if constexpr (E_STATIC > 0) {
        #pragma unroll
        for (int g = 0; g < E_STATIC; ++g) {
            const uint32_t m = __ballot_sync(0xffffffffu, e == g);
            if (e == g) intra_rank = static_cast<uint8_t>(__popc(m & lane_mask_lt));
            if (lane == 0) smem_wcnt[g][warp_id] = static_cast<uint16_t>(__popc(m));
        }
    } else {
        for (int g = 0; g < E; ++g) {
            const uint32_t m = __ballot_sync(0xffffffffu, e == g);
            if (e == g) intra_rank = static_cast<uint8_t>(__popc(m & lane_mask_lt));
            if (lane == 0) smem_wcnt[g][warp_id] = static_cast<uint16_t>(__popc(m));
        }
    }
    __syncthreads();

    // First E threads scan across the 8 warps for each expert g (parallel across experts!)
    if (tid < E) {
        const int g = tid;
        uint16_t acc = 0;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            smem_wpref[g][w] = acc;
            acc = static_cast<uint16_t>(acc + smem_wcnt[g][w]);
        }
        chunk_counts[b * E + g] = static_cast<int32_t>(acc);
    }
    __syncthreads();

    if (idx < N) {
        local_rank[idx] = static_cast<uint8_t>(smem_wpref[e][warp_id] + intra_rank);
    }
}

// Pass 1B: 1 CTA of 256 threads scans chunk_counts[num_chunks, E] in parallel across experts,
// computes DeepGEMM psum meta_E[E], chunk_offsets[num_chunks, E], and fills -1 sentinels
// in slot_to_tk for all padding gaps.
__global__ void moe_scan_chunks_fast_kernel(
    const int32_t* __restrict__ chunk_counts,
    int32_t* __restrict__ chunk_offsets,
    int32_t* __restrict__ meta_E,
    int32_t* __restrict__ slot_to_tk,
    int num_chunks,
    int E,
    int align,
    int mpad
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t smem_totals[32];
    __shared__ int32_t smem_starts[32];
    __shared__ int32_t smem_ends[32];

    // Warps 0..7 handle experts g = warp_id, warp_id + 8, ...
    // First pass: prefix sum over chunks per expert (stored relative to 0 in chunk_offsets)
    for (int g = warp_id; g < E; g += 8) {
        int32_t running = 0;
        for (int base = 0; base < num_chunks; base += 32) {
            const int b = base + lane;
            const int32_t v = (b < num_chunks) ? chunk_counts[b * E + g] : 0;
            int32_t inc = v;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int32_t n = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) inc += n;
            }
            if (b < num_chunks) {
                chunk_offsets[b * E + g] = running + (inc - v);
            }
            running += __shfl_sync(0xffffffffu, inc, 31);
        }
        if (lane == 0) smem_totals[g] = running;
    }
    __syncthreads();

    // Thread 0 computes aligned psum starts & meta_E (E <= 32 iterations)
    if (tid == 0) {
        int32_t running_end = 0;
        const int32_t align_mask = align - 1;
        for (int g = 0; g < E; ++g) {
            const int32_t start_g = (running_end + align_mask) & ~align_mask;
            const int32_t end_g = start_g + smem_totals[g];
            smem_starts[g] = start_g;
            smem_ends[g] = end_g;
            meta_E[g] = end_g;
            running_end = end_g;
        }
    }
    __syncthreads();

    // Add start_g to chunk_offsets[b, g]
    for (int g = warp_id; g < E; g += 8) {
        const int32_t st = smem_starts[g];
        for (int b = lane; b < num_chunks; b += 32) {
            chunk_offsets[b * E + g] += st;
        }
    }

    // Fill padding gaps [end_g, start_{g+1}) and tail [end_{E-1}, mpad) in slot_to_tk with -1
    for (int g = 0; g < E; ++g) {
        const int32_t pad_start = smem_ends[g];
        const int32_t pad_end = (g + 1 < E) ? smem_starts[g + 1] : mpad;
        for (int32_t s = pad_start + tid; s < pad_end; s += blockDim.x) {
            slot_to_tk[s] = -1;
        }
    }
}

// Pass 1C (FUSED): Computes final slots from chunk_offsets + local_rank, writes
// tok_to_slot & slot_to_tk, AND scatters x_TD [T, D] -> x_pad [mpad, D] bf16!
template <typename src_t, typename index_t>
__global__ void moe_assign_and_scatter_vec8_kernel(
    const src_t* __restrict__ src_TD,
    const index_t* __restrict__ ids,
    const int32_t* __restrict__ chunk_offsets,
    const uint8_t* __restrict__ local_rank,
    int32_t* __restrict__ tok_to_slot,
    int32_t* __restrict__ slot_to_tk,
    __nv_bfloat16* __restrict__ dst_pad,
    int T,
    int D,
    int K,
    int E
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (t >= T) return;

    // Resolve K slots for token t (fast lane-shuffle path for K <= 32; general loop for K > 32)
    int32_t my_slot = 0;
    for (int k = lane; k < K; k += 32) {
        const int tk = t * K + k;
        const int b = tk >> 8;
        const int e = static_cast<int>(ids[tk]);
        const int32_t s_val = chunk_offsets[b * E + e] + static_cast<int32_t>(local_rank[tk]);
        if (k == lane) my_slot = s_val;
        tok_to_slot[tk] = s_val;
        slot_to_tk[s_val] = tk;
    }
    if (K > 32) __syncwarp();

    const int d_vec = D >> 3;
    for (int col_v = lane; col_v < d_vec; col_v += 32) {
        uint4 pack;
        if constexpr (sizeof(src_t) == 2) {
            const uint4* src_v = reinterpret_cast<const uint4*>(src_TD + static_cast<int64_t>(t) * D);
            pack = src_v[col_v];
        } else {
            const float4* src_f4 = reinterpret_cast<const float4*>(src_TD + static_cast<int64_t>(t) * D);
            const float4 a = src_f4[col_v * 2];
            const float4 b = src_f4[col_v * 2 + 1];
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&pack);
            p[0] = __floats2bfloat162_rn(a.x, a.y);
            p[1] = __floats2bfloat162_rn(a.z, a.w);
            p[2] = __floats2bfloat162_rn(b.x, b.y);
            p[3] = __floats2bfloat162_rn(b.z, b.w);
        }
        #pragma unroll 4
        for (int k = 0; k < K; ++k) {
            const int32_t slot = (K <= 32)
                ? __shfl_sync(0xffffffffu, my_slot, k)
                : tok_to_slot[static_cast<int64_t>(t) * K + k];
            reinterpret_cast<uint4*>(dst_pad + static_cast<int64_t>(slot) * D)[col_v] = pack;
        }
    }
}

// General fallback for E > 32 or D % 8 != 0
template <typename index_t>
__global__ void moe_count_chunks_generic_kernel(
    const index_t* __restrict__ ids,
    int32_t* __restrict__ chunk_counts,
    uint8_t* __restrict__ local_rank,
    int N,
    int E
) {
    extern __shared__ int32_t smem[];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int idx = b * 256 + tid;
    for (int g = tid; g < E; g += blockDim.x) smem[g] = 0;
    __syncthreads();
    const int e = (idx < N) ? static_cast<int>(ids[idx]) : -1;
    int32_t* block_ids = smem + E;
    block_ids[tid] = e;
    __syncthreads();
    if (e >= 0) {
        int r = 0;
        for (int j = 0; j < tid; ++j) {
            if (block_ids[j] == e) ++r;
        }
        local_rank[idx] = static_cast<uint8_t>(r);
        atomicAdd(&smem[e], 1);
    }
    __syncthreads();
    for (int g = tid; g < E; g += blockDim.x) chunk_counts[b * E + g] = smem[g];
}

__global__ void moe_scan_chunks_generic_kernel(
    const int32_t* __restrict__ chunk_counts,
    int32_t* __restrict__ chunk_offsets,
    int32_t* __restrict__ meta_E,
    int32_t* __restrict__ starts_E,
    int32_t* __restrict__ slot_to_tk,
    int num_chunks,
    int E,
    int align,
    int mpad
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int32_t running_end = 0;
        const int32_t align_mask = align - 1;
        for (int g = 0; g < E; ++g) {
            const int32_t start_g = (running_end + align_mask) & ~align_mask;
            starts_E[g] = start_g;
            int32_t off = start_g;
            for (int b = 0; b < num_chunks; ++b) {
                chunk_offsets[b * E + g] = off;
                off += chunk_counts[b * E + g];
            }
            meta_E[g] = off;
            running_end = off;
        }
    }
    __syncthreads();
    const int tid = threadIdx.x;
    for (int g = 0; g < E; ++g) {
        const int32_t pad_start = meta_E[g];
        const int32_t pad_end = (g + 1 < E) ? starts_E[g + 1] : mpad;
        for (int32_t s = pad_start + tid; s < pad_end; s += blockDim.x) {
            slot_to_tk[s] = -1;
        }
    }
}

template <typename index_t>
__global__ void moe_assign_slots_only_kernel(
    const index_t* __restrict__ ids,
    const int32_t* __restrict__ chunk_offsets,
    const uint8_t* __restrict__ local_rank,
    int32_t* __restrict__ tok_to_slot,
    int32_t* __restrict__ slot_to_tk,
    int N,
    int E
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        const int b = idx >> 8;
        const int e = static_cast<int>(ids[idx]);
        const int32_t slot = chunk_offsets[b * E + e] + static_cast<int32_t>(local_rank[idx]);
        tok_to_slot[idx] = slot;
        slot_to_tk[slot] = idx;
    }
}

// ============================================================================
// 2. Vectorized Warp-per-Token Scatter: src_TD [T, D] -> dst_pad [mpad, D] bf16
// ============================================================================
template <typename src_t>
__global__ void moe_scatter_to_pad_vec8_kernel(
    const src_t* __restrict__ src_TD,
    const int32_t* __restrict__ tok_to_slot,
    __nv_bfloat16* __restrict__ dst_pad,
    int T,
    int D,
    int K
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (t >= T) return;

    const int d_vec = D >> 3;
    const int32_t* t_slots = tok_to_slot + static_cast<int64_t>(t) * K;
    const int32_t my_slot = (lane < K) ? t_slots[lane] : 0;

    for (int col_v = lane; col_v < d_vec; col_v += 32) {
        uint4 pack;
        if constexpr (sizeof(src_t) == 2) {
            pack = reinterpret_cast<const uint4*>(src_TD + static_cast<int64_t>(t) * D)[col_v];
        } else {
            const float4* src_f4 = reinterpret_cast<const float4*>(src_TD + static_cast<int64_t>(t) * D);
            const float4 a = src_f4[col_v * 2];
            const float4 b = src_f4[col_v * 2 + 1];
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&pack);
            p[0] = __floats2bfloat162_rn(a.x, a.y);
            p[1] = __floats2bfloat162_rn(a.z, a.w);
            p[2] = __floats2bfloat162_rn(b.x, b.y);
            p[3] = __floats2bfloat162_rn(b.z, b.w);
        }
        #pragma unroll 4
        for (int k = 0; k < K; ++k) {
            const int32_t slot = (K <= 32) ? __shfl_sync(0xffffffffu, my_slot, k) : t_slots[k];
            reinterpret_cast<uint4*>(dst_pad + static_cast<int64_t>(slot) * D)[col_v] = pack;
        }
    }
}

template <typename src_t>
__global__ void moe_scatter_to_pad_scalar_kernel(
    const src_t* __restrict__ src_TD,
    const int32_t* __restrict__ tok_to_slot,
    __nv_bfloat16* __restrict__ dst_pad,
    int T,
    int D,
    int K
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (t >= T) return;
    const int32_t* t_slots = tok_to_slot + static_cast<int64_t>(t) * K;
    const src_t* srow = src_TD + static_cast<int64_t>(t) * D;
    for (int col = lane; col < D; col += 32) {
        const __nv_bfloat16 val = from_float<__nv_bfloat16>(to_float(srow[col]));
        for (int k = 0; k < K; ++k) {
            dst_pad[static_cast<int64_t>(t_slots[k]) * D + col] = val;
        }
    }
}

// ============================================================================
// 3. Fused LimitedSwiGLU (+ optional pre-W2 router score weighting) Forward
// ============================================================================
template <typename score_t, bool HAS_LIMIT, bool ABSORB_SCORES>
__global__ void moe_swiglu_weight_fwd_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate_up_pad,
    const int32_t* __restrict__ slot_to_tk,
    const score_t* __restrict__ scores,
    __nv_bfloat16* __restrict__ h_pad,
    int mpad,
    int F_dim,
    float limit
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (s >= mpad) return;

    const int32_t tk = __shfl_sync(0xffffffffu, (lane == 0) ? slot_to_tk[s] : 0, 0);
    if (tk < 0) return;

    float score = 1.0f;
    if constexpr (ABSORB_SCORES) {
        score = __shfl_sync(0xffffffffu, (lane == 0) ? to_float(scores[tk]) : 0.0f, 0);
    }

    const int f_vec = F_dim >> 3;
    const uint4* gate_v = reinterpret_cast<const uint4*>(gate_up_pad + static_cast<int64_t>(s) * (2 * F_dim));
    const uint4* up_v = reinterpret_cast<const uint4*>(gate_up_pad + static_cast<int64_t>(s) * (2 * F_dim) + F_dim);
    uint4* out_v = reinterpret_cast<uint4*>(h_pad + static_cast<int64_t>(s) * F_dim);

    for (int col_v = lane; col_v < f_vec; col_v += 32) {
        const uint4 gp = gate_v[col_v];
        const uint4 up = up_v[col_v];
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gp);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&up);
        uint4 op;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&op);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 gf = __bfloat1622float2(g2[i]);
            float2 uf = __bfloat1622float2(u2[i]);
            if constexpr (HAS_LIMIT) {
                gf.x = fminf(gf.x, limit);
                gf.y = fminf(gf.y, limit);
                uf.x = fminf(fmaxf(uf.x, -limit), limit);
                uf.y = fminf(fmaxf(uf.y, -limit), limit);
            }
            const float sx = gf.x / (1.0f + __expf(-gf.x));
            const float sy = gf.y / (1.0f + __expf(-gf.y));
            float ox = sx * uf.x;
            float oy = sy * uf.y;
            if constexpr (ABSORB_SCORES) {
                ox *= score;
                oy *= score;
            }
            o2[i] = __floats2bfloat162_rn(ox, oy);
        }
        out_v[col_v] = op;
    }
}

template <typename score_t, bool HAS_LIMIT, bool ABSORB_SCORES>
__global__ void moe_swiglu_weight_fwd_scalar_kernel(
    const __nv_bfloat16* __restrict__ gate_up_pad,
    const int32_t* __restrict__ slot_to_tk,
    const score_t* __restrict__ scores,
    __nv_bfloat16* __restrict__ h_pad,
    int mpad,
    int F_dim,
    float limit
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (s >= mpad) return;
    const int32_t tk = __shfl_sync(0xffffffffu, (lane == 0) ? slot_to_tk[s] : 0, 0);
    if (tk < 0) return;
    float score = 1.0f;
    if constexpr (ABSORB_SCORES) {
        score = __shfl_sync(0xffffffffu, (lane == 0) ? to_float(scores[tk]) : 0.0f, 0);
    }
    const __nv_bfloat16* grow = gate_up_pad + static_cast<int64_t>(s) * (2 * F_dim);
    const __nv_bfloat16* urow = grow + F_dim;
    __nv_bfloat16* orow = h_pad + static_cast<int64_t>(s) * F_dim;
    for (int col = lane; col < F_dim; col += 32) {
        float g = to_float(grow[col]);
        float u = to_float(urow[col]);
        if constexpr (HAS_LIMIT) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        float o = (g / (1.0f + __expf(-g))) * u;
        if constexpr (ABSORB_SCORES) o *= score;
        orow[col] = from_float<__nv_bfloat16>(o);
    }
}

// ============================================================================
// 4. Fused LimitedSwiGLU (+ optional pre-W2 weighting) Backward
// ============================================================================
template <typename score_t, bool HAS_LIMIT, bool ABSORB_SCORES, bool NEED_DSCORES>
__global__ void moe_swiglu_weight_bwd_vec8_kernel(
    const __nv_bfloat16* __restrict__ dh_pad,
    const __nv_bfloat16* __restrict__ gate_up_pad,
    const int32_t* __restrict__ slot_to_tk,
    const score_t* __restrict__ scores,
    __nv_bfloat16* __restrict__ dgu_pad,
    score_t* __restrict__ grad_scores,
    int mpad,
    int F_dim,
    float limit
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (s >= mpad) return;

    const int32_t tk = __shfl_sync(0xffffffffu, (lane == 0) ? slot_to_tk[s] : 0, 0);
    if (tk < 0) return;

    float score = 1.0f;
    if constexpr (ABSORB_SCORES) {
        score = __shfl_sync(0xffffffffu, (lane == 0) ? to_float(scores[tk]) : 0.0f, 0);
    }

    const int f_vec = F_dim >> 3;
    const uint4* dh_v = reinterpret_cast<const uint4*>(dh_pad + static_cast<int64_t>(s) * F_dim);
    const uint4* gate_v = reinterpret_cast<const uint4*>(gate_up_pad + static_cast<int64_t>(s) * (2 * F_dim));
    const uint4* up_v = reinterpret_cast<const uint4*>(gate_up_pad + static_cast<int64_t>(s) * (2 * F_dim) + F_dim);
    uint4* dgate_v = reinterpret_cast<uint4*>(dgu_pad + static_cast<int64_t>(s) * (2 * F_dim));
    uint4* dup_v = reinterpret_cast<uint4*>(dgu_pad + static_cast<int64_t>(s) * (2 * F_dim) + F_dim);

    float ds_acc = 0.0f;

    for (int col_v = lane; col_v < f_vec; col_v += 32) {
        const uint4 dp = dh_v[col_v];
        const uint4 gp = gate_v[col_v];
        const uint4 up = up_v[col_v];
        const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dp);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gp);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&up);

        uint4 dgp, dup_p;
        __nv_bfloat162* dg2 = reinterpret_cast<__nv_bfloat162*>(&dgp);
        __nv_bfloat162* du2 = reinterpret_cast<__nv_bfloat162*>(&dup_p);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 df = __bfloat1622float2(d2[i]);
            const float2 gr = __bfloat1622float2(g2[i]);
            const float2 ur = __bfloat1622float2(u2[i]);

            float gx = gr.x, gy = gr.y;
            float ux = ur.x, uy = ur.y;
            float gmx = 1.0f, gmy = 1.0f, umx = 1.0f, umy = 1.0f;
            if constexpr (HAS_LIMIT) {
                gmx = (gx < limit) ? 1.0f : 0.0f;
                gmy = (gy < limit) ? 1.0f : 0.0f;
                gx = fminf(gx, limit);
                gy = fminf(gy, limit);
                umx = (ux > -limit && ux < limit) ? 1.0f : 0.0f;
                umy = (uy > -limit && uy < limit) ? 1.0f : 0.0f;
                ux = fminf(fmaxf(ux, -limit), limit);
                uy = fminf(fmaxf(uy, -limit), limit);
            }

            const float sigx = 1.0f / (1.0f + __expf(-gx));
            const float sigy = 1.0f / (1.0f + __expf(-gy));
            const float silux = gx * sigx;
            const float siluy = gy * sigy;

            if constexpr (NEED_DSCORES) {
                ds_acc += df.x * (silux * ux) + df.y * (siluy * uy);
            }

            const float dax = ABSORB_SCORES ? (df.x * score) : df.x;
            const float day = ABSORB_SCORES ? (df.y * score) : df.y;
            const float dsilux = sigx * (1.0f + gx * (1.0f - sigx));
            const float dsiluy = sigy * (1.0f + gy * (1.0f - sigy));

            dg2[i] = __floats2bfloat162_rn(dax * ux * dsilux * gmx, day * uy * dsiluy * gmy);
            du2[i] = __floats2bfloat162_rn(dax * silux * umx, day * siluy * umy);
        }
        dgate_v[col_v] = dgp;
        dup_v[col_v] = dup_p;
    }

    if constexpr (NEED_DSCORES) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ds_acc += __shfl_xor_sync(0xffffffffu, ds_acc, off);
        }
        if (lane == 0) {
            grad_scores[tk] = from_float<score_t>(ds_acc);
        }
    }
}

template <typename score_t, bool HAS_LIMIT, bool ABSORB_SCORES, bool NEED_DSCORES>
__global__ void moe_swiglu_weight_bwd_scalar_kernel(
    const __nv_bfloat16* __restrict__ dh_pad,
    const __nv_bfloat16* __restrict__ gate_up_pad,
    const int32_t* __restrict__ slot_to_tk,
    const score_t* __restrict__ scores,
    __nv_bfloat16* __restrict__ dgu_pad,
    score_t* __restrict__ grad_scores,
    int mpad,
    int F_dim,
    float limit
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (s >= mpad) return;
    const int32_t tk = __shfl_sync(0xffffffffu, (lane == 0) ? slot_to_tk[s] : 0, 0);
    if (tk < 0) return;
    float score = 1.0f;
    if constexpr (ABSORB_SCORES) {
        score = __shfl_sync(0xffffffffu, (lane == 0) ? to_float(scores[tk]) : 0.0f, 0);
    }
    const __nv_bfloat16* drow = dh_pad + static_cast<int64_t>(s) * F_dim;
    const __nv_bfloat16* grow = gate_up_pad + static_cast<int64_t>(s) * (2 * F_dim);
    const __nv_bfloat16* urow = grow + F_dim;
    __nv_bfloat16* dgrow = dgu_pad + static_cast<int64_t>(s) * (2 * F_dim);
    __nv_bfloat16* durow = dgrow + F_dim;
    float ds_acc = 0.0f;
    for (int col = lane; col < F_dim; col += 32) {
        const float dh = to_float(drow[col]);
        float g = to_float(grow[col]);
        float u = to_float(urow[col]);
        float gm = 1.0f, um = 1.0f;
        if constexpr (HAS_LIMIT) {
            gm = (g < limit) ? 1.0f : 0.0f;
            g = fminf(g, limit);
            um = (u > -limit && u < limit) ? 1.0f : 0.0f;
            u = fminf(fmaxf(u, -limit), limit);
        }
        const float sig = 1.0f / (1.0f + __expf(-g));
        const float silu_g = g * sig;
        if constexpr (NEED_DSCORES) ds_acc += dh * (silu_g * u);
        const float da = ABSORB_SCORES ? (dh * score) : dh;
        dgrow[col] = from_float<__nv_bfloat16>(da * u * sig * (1.0f + g * (1.0f - sig)) * gm);
        durow[col] = from_float<__nv_bfloat16>(da * silu_g * um);
    }
    if constexpr (NEED_DSCORES) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ds_acc += __shfl_xor_sync(0xffffffffu, ds_acc, off);
        if (lane == 0) grad_scores[tk] = from_float<score_t>(ds_acc);
    }
}

// ============================================================================
// 5. Deterministic Atomic-Free Gather-Sum Combine / dX Unpermute
// ============================================================================
template <typename dst_t, typename score_t, bool USE_SCORES>
__global__ void moe_gather_sum_vec8_kernel(
    const __nv_bfloat16* __restrict__ src_pad,
    const int32_t* __restrict__ tok_to_slot,
    const score_t* __restrict__ scores,
    dst_t* __restrict__ dst_TD,
    int T,
    int D,
    int K
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (t >= T) return;

    const int d_vec = D >> 3;
    const int32_t* t_slots = tok_to_slot + static_cast<int64_t>(t) * K;
    const score_t* t_scores = USE_SCORES ? (scores + static_cast<int64_t>(t) * K) : nullptr;
    const int32_t my_slot = (lane < K) ? t_slots[lane] : 0;
    const float my_w = (USE_SCORES && lane < K) ? to_float(t_scores[lane]) : 1.0f;

    for (int col_v = lane; col_v < d_vec; col_v += 32) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll 4
        for (int k = 0; k < K; ++k) {
            const int32_t slot = (K <= 32) ? __shfl_sync(0xffffffffu, my_slot, k) : t_slots[k];
            const float w = USE_SCORES
                ? ((K <= 32) ? __shfl_sync(0xffffffffu, my_w, k) : to_float(t_scores[k]))
                : 1.0f;
            const uint4 pack = reinterpret_cast<const uint4*>(
                src_pad + static_cast<int64_t>(slot) * D
            )[col_v];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pack);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(p2[i]);
                if constexpr (USE_SCORES) {
                    acc[i * 2] += w * f.x;
                    acc[i * 2 + 1] += w * f.y;
                } else {
                    acc[i * 2] += f.x;
                    acc[i * 2 + 1] += f.y;
                }
            }
        }
        if constexpr (sizeof(dst_t) == 2) {
            uint4 op;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&op);
            #pragma unroll
            for (int i = 0; i < 4; ++i) o2[i] = __floats2bfloat162_rn(acc[i * 2], acc[i * 2 + 1]);
            reinterpret_cast<uint4*>(dst_TD + static_cast<int64_t>(t) * D)[col_v] = op;
        } else {
            float4* out_f4 = reinterpret_cast<float4*>(dst_TD + static_cast<int64_t>(t) * D);
            out_f4[col_v * 2] = make_float4(acc[0], acc[1], acc[2], acc[3]);
            out_f4[col_v * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
        }
    }
}

template <typename dst_t, typename score_t, bool USE_SCORES>
__global__ void moe_gather_sum_scalar_kernel(
    const __nv_bfloat16* __restrict__ src_pad,
    const int32_t* __restrict__ tok_to_slot,
    const score_t* __restrict__ scores,
    dst_t* __restrict__ dst_TD,
    int T,
    int D,
    int K
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (t >= T) return;
    const int32_t* t_slots = tok_to_slot + static_cast<int64_t>(t) * K;
    const score_t* t_scores = USE_SCORES ? (scores + static_cast<int64_t>(t) * K) : nullptr;
    dst_t* drow = dst_TD + static_cast<int64_t>(t) * D;
    for (int col = lane; col < D; col += 32) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float w = USE_SCORES ? to_float(t_scores[k]) : 1.0f;
            acc += w * to_float(src_pad[static_cast<int64_t>(t_slots[k]) * D + col]);
        }
        drow[col] = from_float<dst_t>(acc);
    }
}

// ============================================================================
// 6. Post-W2 Weighted Combine Backward (when absorb_router_scores=False)
// ============================================================================
template <typename go_t, typename score_t, bool NEED_DSCORES>
__global__ void moe_post_combine_bwd_kernel(
    const go_t* __restrict__ grad_out_TD,
    const __nv_bfloat16* __restrict__ y_pad,
    const int32_t* __restrict__ tok_to_slot,
    const score_t* __restrict__ scores,
    __nv_bfloat16* __restrict__ dy_pad,
    score_t* __restrict__ grad_scores,
    int T,
    int D,
    int K
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (t >= T) return;
    const go_t* go_row = grad_out_TD + static_cast<int64_t>(t) * D;
    const int32_t* t_slots = tok_to_slot + static_cast<int64_t>(t) * K;
    const score_t* t_scores = scores + static_cast<int64_t>(t) * K;
    for (int k = 0; k < K; ++k) {
        const int32_t slot = t_slots[k];
        const float w = to_float(t_scores[k]);
        const __nv_bfloat16* y_row = y_pad + static_cast<int64_t>(slot) * D;
        __nv_bfloat16* dy_row = dy_pad + static_cast<int64_t>(slot) * D;
        float ds = 0.0f;
        for (int col = lane; col < D; col += 32) {
            const float gv = to_float(go_row[col]);
            dy_row[col] = from_float<__nv_bfloat16>(gv * w);
            if constexpr (NEED_DSCORES) ds += gv * to_float(y_row[col]);
        }
        if constexpr (NEED_DSCORES) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ds += __shfl_xor_sync(0xffffffffu, ds, off);
            if (lane == 0) grad_scores[static_cast<int64_t>(t) * K + k] = from_float<score_t>(ds);
        }
    }
}

// ============================================================================
// 7. Fused Weight Cast (and optional Transpose for align<=64 K-major bwd)
// ============================================================================
__global__ void cast_two_fp32_to_bf16_kernel(
    const float* __restrict__ w1, __nv_bfloat16* __restrict__ o1, int64_t n1,
    const float* __restrict__ w2, __nv_bfloat16* __restrict__ o2, int64_t n2
) {
    const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx < n1) {
        const float4 a = *reinterpret_cast<const float4*>(w1 + idx);
        __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
        uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&p0); pk.y = *reinterpret_cast<uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(o1 + idx) = pk;
    } else if (idx - n1 < n2) {
        const int64_t j = idx - n1;
        const float4 a = *reinterpret_cast<const float4*>(w2 + j);
        __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
        uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&p0); pk.y = *reinterpret_cast<uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(o2 + j) = pk;
    }
}

// Batched 32x32 shared-memory cast+transpose: [E, O, I] -> bf16 [E, O, I] and bf16 [E, I, O]
template <typename in_t, bool WRITE_DIRECT>
__global__ void cast_and_transpose_3d_kernel(
    const in_t* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_direct,
    __nv_bfloat16* __restrict__ dst_trans,
    int E, int O, int I
) {
    __shared__ __nv_bfloat16 tile[32][33];
    const int e = blockIdx.z;
    const int o0 = blockIdx.y * 32;
    const int i0 = blockIdx.x * 32;
    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7
    const int64_t base = static_cast<int64_t>(e) * O * I;

    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int r = o0 + ty + k;
        const int c = i0 + tx;
        if (r < O && c < I) {
            const __nv_bfloat16 v = from_float<__nv_bfloat16>(to_float(src[base + static_cast<int64_t>(r) * I + c]));
            tile[ty + k][tx] = v;
            if constexpr (WRITE_DIRECT) {
                dst_direct[base + static_cast<int64_t>(r) * I + c] = v;
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int r = i0 + ty + k;
        const int c = o0 + tx;
        if (r < I && c < O) {
            dst_trans[base + static_cast<int64_t>(r) * O + c] = tile[tx][ty + k];
        }
    }
}

// ============================================================================
// 8. Zero-Transpose SM120 K-Grouped BF16 TN GEMM (cp.async + ldmatrix.trans + mma.m16n8k16)
//    Reads row-major A [mpad, M] and B [mpad, N] directly, skips all padding rows,
//    writes D [E, M, N] directly in fp32 or bf16, zeroes empty groups in-kernel.
// ============================================================================
template <typename out_t, int BM, int BN, int BK, int WM, int WN, int NUM_STAGES, int MIN_BLOCKS>
__global__ __launch_bounds__((BM / WM) * (BN / WN) * 32, MIN_BLOCKS)
void k_grouped_bf16_tn_sm120_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    out_t* __restrict__ D,
    const int32_t* __restrict__ meta_E,
    int E, int M, int N, int align
) {
    constexpr int WARPS_M = BM / WM;
    constexpr int WARPS_N = BN / WN;
    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
    constexpr int MT = WM / 16;
    constexpr int NT = WN / 8;
    constexpr int NP = NT / 2;
    constexpr int A_CHUNKS = BM / 8;
    constexpr int B_CHUNKS = BN / 8;
    constexpr int K_STEPS = BK / 16;

    const int num_m_tiles = M / BM;
    const int num_n_tiles = N / BN;
    const int mn_tiles = num_m_tiles * num_n_tiles;
    const int g = blockIdx.x / mn_tiles;
    const int mn = blockIdx.x % mn_tiles;
    const int bm = mn / num_n_tiles;
    const int bn = mn % num_n_tiles;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    const int32_t align_mask = align - 1;
    const int32_t k_start_g = (g == 0) ? 0 : ((meta_E[g - 1] + align_mask) & ~align_mask);
    const int32_t k_end_g = meta_E[g];
    const int32_t len_g = k_end_g - k_start_g;
    const int32_t m_base = bm * BM;
    const int32_t n_base = bn * BN;
    const int32_t num_kt = (len_g + BK - 1) / BK;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

    if (num_kt > 0) {
        extern __shared__ __align__(128) uint8_t smem_raw[];
        constexpr uint32_t STAGE_A_BYTES = BK * BM * 2;
        constexpr uint32_t STAGE_B_BYTES = BK * BN * 2;
        const uint32_t smem_a_base = cvta_smem(smem_raw);
        const uint32_t smem_b_base = smem_a_base + NUM_STAGES * STAGE_A_BYTES;

        auto swiz = [](int r, int c) __attribute__((always_inline)) {
            return ((c & ~7) | ((c & 7) ^ (r & 7)));
        };

        constexpr int A_LOADS = (BK * A_CHUNKS) / NUM_THREADS;
        constexpr int B_LOADS = (BK * B_CHUNKS) / NUM_THREADS;
        constexpr int A_ROW_STEP = NUM_THREADS / A_CHUNKS;
        constexpr int B_ROW_STEP = NUM_THREADS / B_CHUNKS;
        const int a_r0 = tid / A_CHUNKS;
        const int a_c = tid % A_CHUNKS;
        const int b_r0 = tid / B_CHUNKS;
        const int b_c = tid % B_CHUNKS;

        uint32_t a_smem_off[A_LOADS];
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i) {
            const int r = a_r0 + i * A_ROW_STEP;
            a_smem_off[i] = (r * A_CHUNKS + swiz(r, a_c)) * 16;
        }
        uint32_t b_smem_off[B_LOADS];
        #pragma unroll
        for (int i = 0; i < B_LOADS; ++i) {
            const int r = b_r0 + i * B_ROW_STEP;
            b_smem_off[i] = (r * B_CHUNKS + swiz(r, b_c)) * 16;
        }

        const int a_lane_r = ((lane >> 4) * 8) + (lane & 7);
        const int a_lane_c_off = (lane >> 3) & 1;
        const int b_lane_r = (((lane >> 3) & 1) * 8) + (lane & 7);
        const int b_lane_c_off = (lane >> 4);
        const int a_m_chunk_base = warp_m * (WM / 8);
        const int b_n_chunk_base = warp_n * (WN / 8);

        uint32_t ldm_a_off[K_STEPS][MT];
        uint32_t ldm_b_off[K_STEPS][NP];
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int ar = ks * 16 + a_lane_r;
            const int br = ks * 16 + b_lane_r;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int c = swiz(ar, a_m_chunk_base + mt * 2 + a_lane_c_off);
                ldm_a_off[ks][mt] = (ar * A_CHUNKS + c) * 16;
            }
            #pragma unroll
            for (int np = 0; np < NP; ++np) {
                const int c = swiz(br, b_n_chunk_base + np * 2 + b_lane_c_off);
                ldm_b_off[ks][np] = (br * B_CHUNKS + c) * 16;
            }
        }

        auto issue_load = [&](int kt_idx, int stage) {
            const int32_t k_base = k_start_g + kt_idx * BK;
            const uint32_t sa = smem_a_base + stage * STAGE_A_BYTES;
            const uint32_t sb = smem_b_base + stage * STAGE_B_BYTES;
            #pragma unroll
            for (int i = 0; i < A_LOADS; ++i) {
                const int32_t k = k_base + a_r0 + i * A_ROW_STEP;
                const bool p = (k < k_end_g);
                const int32_t ks = p ? k : k_start_g;
                cp_async_cg_16(sa + a_smem_off[i], A + static_cast<int64_t>(ks) * M + m_base + a_c * 8, p);
            }
            #pragma unroll
            for (int i = 0; i < B_LOADS; ++i) {
                const int32_t k = k_base + b_r0 + i * B_ROW_STEP;
                const bool p = (k < k_end_g);
                const int32_t ks = p ? k : k_start_g;
                cp_async_cg_16(sb + b_smem_off[i], B + static_cast<int64_t>(ks) * N + n_base + b_c * 8, p);
            }
            cp_async_commit();
        };

        const int preload = min(NUM_STAGES - 1, num_kt);
        for (int s = 0; s < preload; ++s) issue_load(s, s);

        uint32_t a_frag[2][MT][4];
        uint32_t b_frag[2][NT][2];

        for (int kt = 0; kt < num_kt; ++kt) {
            const int stage = kt % NUM_STAGES;
            if (kt + (NUM_STAGES - 1) < num_kt) cp_async_wait<NUM_STAGES - 2>();
            else cp_async_wait<0>();
            __syncthreads();

            const uint32_t sa = smem_a_base + stage * STAGE_A_BYTES;
            const uint32_t sb = smem_b_base + stage * STAGE_B_BYTES;

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldmatrix_x4_trans(a_frag[0][mt][0], a_frag[0][mt][1], a_frag[0][mt][2], a_frag[0][mt][3], sa + ldm_a_off[0][mt]);
            #pragma unroll
            for (int np = 0; np < NP; ++np)
                ldmatrix_x4_trans(b_frag[0][np*2][0], b_frag[0][np*2][1], b_frag[0][np*2+1][0], b_frag[0][np*2+1][1], sb + ldm_b_off[0][np]);

            #pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                const int cur = ks & 1;
                const int nxt = cur ^ 1;
                if (ks + 1 < K_STEPS) {
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
                        ldmatrix_x4_trans(a_frag[nxt][mt][0], a_frag[nxt][mt][1], a_frag[nxt][mt][2], a_frag[nxt][mt][3], sa + ldm_a_off[ks + 1][mt]);
                    #pragma unroll
                    for (int np = 0; np < NP; ++np)
                        ldmatrix_x4_trans(b_frag[nxt][np*2][0], b_frag[nxt][np*2][1], b_frag[nxt][np*2+1][0], b_frag[nxt][np*2+1][1], sb + ldm_b_off[ks + 1][np]);
                } else {
                    const int next_kt = kt + (NUM_STAGES - 1);
                    if (next_kt < num_kt) issue_load(next_kt, next_kt % NUM_STAGES);
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[cur][mt][0], a_frag[cur][mt][1], a_frag[cur][mt][2], a_frag[cur][mt][3],
                            b_frag[cur][nt][0], b_frag[cur][nt][1]
                        );
                    }
                }
            }
        }
    }

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    out_t* D_out = D + static_cast<int64_t>(g) * M * N;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = m_base + warp_m * WM + mt * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c0 = n_base + warp_n * WN + nt * 8 + tid_in_grp * 2;
            if constexpr (sizeof(out_t) == 4) {
                *reinterpret_cast<float2*>(D_out + static_cast<int64_t>(r0) * N + c0) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                *reinterpret_cast<float2*>(D_out + static_cast<int64_t>(r1) * N + c0) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            } else {
                *reinterpret_cast<__nv_bfloat162*>(D_out + static_cast<int64_t>(r0) * N + c0) = __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                *reinterpret_cast<__nv_bfloat162*>(D_out + static_cast<int64_t>(r1) * N + c0) = __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
            }
        }
    }
}

} // namespace v41_moe_mega
"""

# Host-side ATen/PyBind launcher wrapper (strictly separated from device kernels).
_CPP_WRAPPER_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> moe_plan_and_scatter(
    const torch::Tensor& x_TD,
    const torch::Tensor& topk_ids_TK,
    int E,
    int align,
    int mpad
) {
    TORCH_CHECK(x_TD.is_cuda() && topk_ids_TK.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(x_TD.dim() == 2 && topk_ids_TK.dim() == 2, "Expected 2D x_TD and topk_ids_TK");
    TORCH_CHECK((align & (align - 1)) == 0 && align >= 32, "align must be power of two >= 32");
    const c10::cuda::CUDAGuard guard(x_TD.device());

    auto x = x_TD.contiguous();
    auto ids = topk_ids_TK.contiguous();
    const int T = static_cast<int>(x.size(0));
    const int D = static_cast<int>(x.size(1));
    const int K = static_cast<int>(ids.size(1));
    const int N = T * K;
    TORCH_CHECK(static_cast<int>(ids.size(0)) == T, "Token count mismatch between x_TD and topk_ids_TK");

    auto opts_i32 = x.options().dtype(torch::kInt32);
    auto meta_E = torch::empty({E}, opts_i32);
    auto tok_to_slot = torch::empty({N}, opts_i32);
    auto slot_to_tk = torch::empty({mpad}, opts_i32);
    auto x_pad = torch::empty({mpad, D}, x.options().dtype(torch::kBFloat16));

    const int num_chunks = (N + 255) / 256;
    auto chunk_counts = torch::empty({num_chunks, E}, opts_i32);
    auto chunk_offsets = torch::empty({num_chunks, E}, opts_i32);
    auto local_rank = torch::empty({N}, x.options().dtype(torch::kUInt8));

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    auto launch_plan_scatter = [&](auto idx_tag) {
        using index_t = decltype(idx_tag);
        const index_t* ids_ptr = ids.data_ptr<index_t>();
        uint8_t* lrank_ptr = local_rank.data_ptr<uint8_t>();

        if (E <= 32) {
            if (E == 8) {
                v41_moe_mega::moe_count_chunks_fast_kernel<index_t, 8><<<num_chunks, 256, 0, stream>>>(
                    ids_ptr, chunk_counts.data_ptr<int32_t>(), lrank_ptr, N, E);
            } else {
                v41_moe_mega::moe_count_chunks_fast_kernel<index_t, 0><<<num_chunks, 256, 0, stream>>>(
                    ids_ptr, chunk_counts.data_ptr<int32_t>(), lrank_ptr, N, E);
            }
            v41_moe_mega::moe_scan_chunks_fast_kernel<<<1, 256, 0, stream>>>(
                chunk_counts.data_ptr<int32_t>(), chunk_offsets.data_ptr<int32_t>(),
                meta_E.data_ptr<int32_t>(), slot_to_tk.data_ptr<int32_t>(),
                num_chunks, E, align, mpad);
        } else {
            auto starts_E = torch::empty({E}, opts_i32);
            const size_t smem = static_cast<size_t>(E + 256) * sizeof(int32_t);
            v41_moe_mega::moe_count_chunks_generic_kernel<index_t><<<num_chunks, 256, smem, stream>>>(
                ids_ptr, chunk_counts.data_ptr<int32_t>(), lrank_ptr, N, E);
            v41_moe_mega::moe_scan_chunks_generic_kernel<<<1, 256, 0, stream>>>(
                chunk_counts.data_ptr<int32_t>(), chunk_offsets.data_ptr<int32_t>(),
                meta_E.data_ptr<int32_t>(), starts_E.data_ptr<int32_t>(),
                slot_to_tk.data_ptr<int32_t>(), num_chunks, E, align, mpad);
        }

        constexpr int WARPS_PER_BLOCK = 4;
        const int blocks = (T + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        auto* dp = reinterpret_cast<__nv_bfloat16*>(x_pad.data_ptr<at::BFloat16>());

        if ((D & 7) == 0) {
            if (x.scalar_type() == torch::kBFloat16) {
                auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
                v41_moe_mega::moe_assign_and_scatter_vec8_kernel<__nv_bfloat16, index_t><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                    xp, ids_ptr, chunk_offsets.data_ptr<int32_t>(), lrank_ptr,
                    tok_to_slot.data_ptr<int32_t>(), slot_to_tk.data_ptr<int32_t>(), dp, T, D, K, E);
            } else if (x.scalar_type() == torch::kFloat32) {
                v41_moe_mega::moe_assign_and_scatter_vec8_kernel<float, index_t><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                    x.data_ptr<float>(), ids_ptr, chunk_offsets.data_ptr<int32_t>(), lrank_ptr,
                    tok_to_slot.data_ptr<int32_t>(), slot_to_tk.data_ptr<int32_t>(), dp, T, D, K, E);
            } else {
                TORCH_CHECK(false, "x_TD must be bfloat16 or float32");
            }
        } else {
            v41_moe_mega::moe_assign_slots_only_kernel<index_t><<<(N + 255) / 256, 256, 0, stream>>>(
                ids_ptr, chunk_offsets.data_ptr<int32_t>(), lrank_ptr,
                tok_to_slot.data_ptr<int32_t>(), slot_to_tk.data_ptr<int32_t>(), N, E);
            if (x.scalar_type() == torch::kBFloat16) {
                auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
                v41_moe_mega::moe_scatter_to_pad_scalar_kernel<__nv_bfloat16><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                    xp, tok_to_slot.data_ptr<int32_t>(), dp, T, D, K);
            } else if (x.scalar_type() == torch::kFloat32) {
                v41_moe_mega::moe_scatter_to_pad_scalar_kernel<float><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                    x.data_ptr<float>(), tok_to_slot.data_ptr<int32_t>(), dp, T, D, K);
            } else {
                TORCH_CHECK(false, "x_TD must be bfloat16 or float32");
            }
        }
    };

    if (ids.scalar_type() == torch::kInt64) launch_plan_scatter(int64_t{});
    else if (ids.scalar_type() == torch::kInt32) launch_plan_scatter(int32_t{});
    else TORCH_CHECK(false, "topk_expert_ids_TK must be int32 or int64");

    return std::make_tuple(x_pad, meta_E, tok_to_slot, slot_to_tk);
}

torch::Tensor moe_scatter_to_pad(
    const torch::Tensor& src_TD,
    const torch::Tensor& tok_to_slot,
    int K,
    int mpad
) {
    TORCH_CHECK(src_TD.is_cuda() && tok_to_slot.is_cuda(), "Inputs must be CUDA tensors");
    const c10::cuda::CUDAGuard guard(src_TD.device());
    auto src = src_TD.contiguous();
    const int T = static_cast<int>(src.size(0));
    const int D = static_cast<int>(src.size(1));
    auto dst_pad = torch::empty({mpad, D}, src.options().dtype(torch::kBFloat16));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    constexpr int WARPS_PER_BLOCK = 4;
    const int blocks = (T + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto* dp = reinterpret_cast<__nv_bfloat16*>(dst_pad.data_ptr<at::BFloat16>());
    if (src.scalar_type() == torch::kBFloat16) {
        auto* sp = reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>());
        if ((D & 7) == 0)
            v41_moe_mega::moe_scatter_to_pad_vec8_kernel<__nv_bfloat16><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                sp, tok_to_slot.data_ptr<int32_t>(), dp, T, D, K);
        else
            v41_moe_mega::moe_scatter_to_pad_scalar_kernel<__nv_bfloat16><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                sp, tok_to_slot.data_ptr<int32_t>(), dp, T, D, K);
    } else if (src.scalar_type() == torch::kFloat32) {
        auto* sp = src.data_ptr<float>();
        if ((D & 7) == 0)
            v41_moe_mega::moe_scatter_to_pad_vec8_kernel<float><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                sp, tok_to_slot.data_ptr<int32_t>(), dp, T, D, K);
        else
            v41_moe_mega::moe_scatter_to_pad_scalar_kernel<float><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                sp, tok_to_slot.data_ptr<int32_t>(), dp, T, D, K);
    } else {
        TORCH_CHECK(false, "src_TD must be bfloat16 or float32");
    }
    return dst_pad;
}

torch::Tensor moe_swiglu_weight_fwd(
    const torch::Tensor& gate_up_pad,
    const torch::Tensor& slot_to_tk,
    const torch::Tensor& scores,
    double swiglu_limit,
    bool absorb_scores
) {
    TORCH_CHECK(gate_up_pad.is_cuda() && gate_up_pad.scalar_type() == torch::kBFloat16, "gate_up_pad must be CUDA bf16");
    const c10::cuda::CUDAGuard guard(gate_up_pad.device());
    const int mpad = static_cast<int>(gate_up_pad.size(0));
    const int F_dim = static_cast<int>(gate_up_pad.size(1)) / 2;
    auto h_pad = torch::empty({mpad, F_dim}, gate_up_pad.options());
    auto sc = scores.contiguous();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    constexpr int WARPS_PER_BLOCK = 4;
    const int blocks = (mpad + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const bool has_limit = (swiglu_limit > 0.0) && std::isfinite(swiglu_limit);
    const float flim = static_cast<float>(swiglu_limit);

    auto* gup = reinterpret_cast<const __nv_bfloat16*>(gate_up_pad.data_ptr<at::BFloat16>());
    auto* hp = reinterpret_cast<__nv_bfloat16*>(h_pad.data_ptr<at::BFloat16>());
    const int32_t* s2t = slot_to_tk.data_ptr<int32_t>();

    auto launch = [&](auto score_tag, auto lim_tag, auto abs_tag) {
        using score_t = decltype(score_tag);
        constexpr bool HL = decltype(lim_tag)::value;
        constexpr bool AS = decltype(abs_tag)::value;
        const score_t* sp = nullptr;
        if constexpr (AS) {
            if constexpr (sizeof(score_t) == 2) sp = reinterpret_cast<const score_t*>(sc.data_ptr<at::BFloat16>());
            else sp = reinterpret_cast<const score_t*>(sc.data_ptr<float>());
        }
        if ((F_dim & 7) == 0)
            v41_moe_mega::moe_swiglu_weight_fwd_vec8_kernel<score_t, HL, AS><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                gup, s2t, sp, hp, mpad, F_dim, flim);
        else
            v41_moe_mega::moe_swiglu_weight_fwd_scalar_kernel<score_t, HL, AS><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                gup, s2t, sp, hp, mpad, F_dim, flim);
    };
    auto dispatch_flags = [&](auto score_tag) {
        if (has_limit && absorb_scores) launch(score_tag, std::true_type{}, std::true_type{});
        else if (has_limit && !absorb_scores) launch(score_tag, std::true_type{}, std::false_type{});
        else if (!has_limit && absorb_scores) launch(score_tag, std::false_type{}, std::true_type{});
        else launch(score_tag, std::false_type{}, std::false_type{});
    };
    if (!absorb_scores || sc.scalar_type() == torch::kFloat32) dispatch_flags(float{});
    else if (sc.scalar_type() == torch::kBFloat16) dispatch_flags(__nv_bfloat16{});
    else TORCH_CHECK(false, "scores must be float32 or bfloat16");
    return h_pad;
}

std::tuple<torch::Tensor, torch::Tensor> moe_swiglu_weight_bwd(
    const torch::Tensor& dh_pad,
    const torch::Tensor& gate_up_pad,
    const torch::Tensor& slot_to_tk,
    const torch::Tensor& scores,
    double swiglu_limit,
    bool absorb_scores,
    bool need_dscores
) {
    const c10::cuda::CUDAGuard guard(dh_pad.device());
    const int mpad = static_cast<int>(dh_pad.size(0));
    const int F_dim = static_cast<int>(dh_pad.size(1));
    auto dgu_pad = torch::empty({mpad, 2 * F_dim}, gate_up_pad.options());
    auto sc = scores.contiguous();
    auto grad_scores = need_dscores ? torch::empty_like(sc) : torch::empty({0}, sc.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    constexpr int WARPS_PER_BLOCK = 4;
    const int blocks = (mpad + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const bool has_limit = (swiglu_limit > 0.0) && std::isfinite(swiglu_limit);
    const float flim = static_cast<float>(swiglu_limit);

    auto* dhp = reinterpret_cast<const __nv_bfloat16*>(dh_pad.data_ptr<at::BFloat16>());
    auto* gup = reinterpret_cast<const __nv_bfloat16*>(gate_up_pad.data_ptr<at::BFloat16>());
    auto* dgup = reinterpret_cast<__nv_bfloat16*>(dgu_pad.data_ptr<at::BFloat16>());
    const int32_t* s2t = slot_to_tk.data_ptr<int32_t>();

    auto launch = [&](auto score_tag, auto lim_tag, auto abs_tag, auto ds_tag) {
        using score_t = decltype(score_tag);
        constexpr bool HL = decltype(lim_tag)::value;
        constexpr bool AS = decltype(abs_tag)::value;
        constexpr bool DS = decltype(ds_tag)::value;
        const score_t* sp = nullptr;
        score_t* gsp = nullptr;
        if constexpr (AS) {
            if constexpr (sizeof(score_t) == 2) sp = reinterpret_cast<const score_t*>(sc.data_ptr<at::BFloat16>());
            else sp = reinterpret_cast<const score_t*>(sc.data_ptr<float>());
        }
        if constexpr (DS) {
            if constexpr (sizeof(score_t) == 2) gsp = reinterpret_cast<score_t*>(grad_scores.data_ptr<at::BFloat16>());
            else gsp = reinterpret_cast<score_t*>(grad_scores.data_ptr<float>());
        }
        if ((F_dim & 7) == 0)
            v41_moe_mega::moe_swiglu_weight_bwd_vec8_kernel<score_t, HL, AS, DS><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                dhp, gup, s2t, sp, dgup, gsp, mpad, F_dim, flim);
        else
            v41_moe_mega::moe_swiglu_weight_bwd_scalar_kernel<score_t, HL, AS, DS><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                dhp, gup, s2t, sp, dgup, gsp, mpad, F_dim, flim);
    };
    auto dispatch_flags = [&](auto score_tag) {
        if (has_limit) {
            if (absorb_scores && need_dscores) launch(score_tag, std::true_type{}, std::true_type{}, std::true_type{});
            else if (absorb_scores && !need_dscores) launch(score_tag, std::true_type{}, std::true_type{}, std::false_type{});
            else launch(score_tag, std::true_type{}, std::false_type{}, std::false_type{});
        } else {
            if (absorb_scores && need_dscores) launch(score_tag, std::false_type{}, std::true_type{}, std::true_type{});
            else if (absorb_scores && !need_dscores) launch(score_tag, std::false_type{}, std::true_type{}, std::false_type{});
            else launch(score_tag, std::false_type{}, std::false_type{}, std::false_type{});
        }
    };
    if (!absorb_scores || sc.scalar_type() == torch::kFloat32) dispatch_flags(float{});
    else if (sc.scalar_type() == torch::kBFloat16) dispatch_flags(__nv_bfloat16{});
    else TORCH_CHECK(false, "scores must be float32 or bfloat16");
    return std::make_tuple(dgu_pad, grad_scores);
}

torch::Tensor moe_gather_sum(
    const torch::Tensor& src_pad,
    const torch::Tensor& tok_to_slot,
    const torch::Tensor& scores,
    int T,
    int K,
    bool out_fp32,
    bool use_scores
) {
    const c10::cuda::CUDAGuard guard(src_pad.device());
    const int D = static_cast<int>(src_pad.size(1));
    auto out_TD = torch::empty({T, D}, src_pad.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
    auto sc = scores.contiguous();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    constexpr int WARPS_PER_BLOCK = 4;
    const int blocks = (T + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto* sp = reinterpret_cast<const __nv_bfloat16*>(src_pad.data_ptr<at::BFloat16>());
    const int32_t* t2s = tok_to_slot.data_ptr<int32_t>();

    auto launch = [&](auto dst_tag, auto sc_tag, auto us_tag) {
        using dst_t = decltype(dst_tag);
        using score_t = decltype(sc_tag);
        constexpr bool US = decltype(us_tag)::value;
        dst_t* op = nullptr;
        if constexpr (sizeof(dst_t) == 2) op = reinterpret_cast<dst_t*>(out_TD.data_ptr<at::BFloat16>());
        else op = reinterpret_cast<dst_t*>(out_TD.data_ptr<float>());
        const score_t* scp = nullptr;
        if constexpr (US) {
            if constexpr (sizeof(score_t) == 2) scp = reinterpret_cast<const score_t*>(sc.data_ptr<at::BFloat16>());
            else scp = reinterpret_cast<const score_t*>(sc.data_ptr<float>());
        }
        if ((D & 7) == 0)
            v41_moe_mega::moe_gather_sum_vec8_kernel<dst_t, score_t, US><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                sp, t2s, scp, op, T, D, K);
        else
            v41_moe_mega::moe_gather_sum_scalar_kernel<dst_t, score_t, US><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
                sp, t2s, scp, op, T, D, K);
    };
    if (!out_fp32) {
        if (!use_scores) launch(__nv_bfloat16{}, float{}, std::false_type{});
        else if (sc.scalar_type() == torch::kFloat32) launch(__nv_bfloat16{}, float{}, std::true_type{});
        else launch(__nv_bfloat16{}, __nv_bfloat16{}, std::true_type{});
    } else {
        if (!use_scores) launch(float{}, float{}, std::false_type{});
        else if (sc.scalar_type() == torch::kFloat32) launch(float{}, float{}, std::true_type{});
        else launch(float{}, __nv_bfloat16{}, std::true_type{});
    }
    return out_TD;
}

std::tuple<torch::Tensor, torch::Tensor> moe_post_combine_bwd(
    const torch::Tensor& grad_out_TD,
    const torch::Tensor& y_pad,
    const torch::Tensor& tok_to_slot,
    const torch::Tensor& scores,
    int K,
    int mpad,
    bool need_dscores
) {
    const c10::cuda::CUDAGuard guard(grad_out_TD.device());
    auto go = grad_out_TD.contiguous();
    auto sc = scores.contiguous();
    const int T = static_cast<int>(go.size(0));
    const int D = static_cast<int>(go.size(1));
    auto dy_pad = torch::empty({mpad, D}, y_pad.options());
    auto grad_scores = need_dscores ? torch::empty_like(sc) : torch::empty({0}, sc.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    constexpr int WARPS_PER_BLOCK = 4;
    const int blocks = (T + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto* yp = reinterpret_cast<const __nv_bfloat16*>(y_pad.data_ptr<at::BFloat16>());
    auto* dyp = reinterpret_cast<__nv_bfloat16*>(dy_pad.data_ptr<at::BFloat16>());
    const int32_t* t2s = tok_to_slot.data_ptr<int32_t>();

    auto launch = [&](auto go_tag, auto sc_tag, auto ds_tag) {
        using go_t = decltype(go_tag);
        using score_t = decltype(sc_tag);
        constexpr bool DS = decltype(ds_tag)::value;
        const go_t* gop = nullptr;
        if constexpr (sizeof(go_t) == 2) gop = reinterpret_cast<const go_t*>(go.data_ptr<at::BFloat16>());
        else gop = reinterpret_cast<const go_t*>(go.data_ptr<float>());
        const score_t* scp = nullptr;
        score_t* gsp = nullptr;
        if constexpr (sizeof(score_t) == 2) {
            scp = reinterpret_cast<const score_t*>(sc.data_ptr<at::BFloat16>());
            if constexpr (DS) gsp = reinterpret_cast<score_t*>(grad_scores.data_ptr<at::BFloat16>());
        } else {
            scp = reinterpret_cast<const score_t*>(sc.data_ptr<float>());
            if constexpr (DS) gsp = reinterpret_cast<score_t*>(grad_scores.data_ptr<float>());
        }
        v41_moe_mega::moe_post_combine_bwd_kernel<go_t, score_t, DS><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
            gop, yp, t2s, scp, dyp, gsp, T, D, K);
    };
    auto dispatch_sc = [&](auto go_tag) {
        if (sc.scalar_type() == torch::kFloat32) {
            if (need_dscores) launch(go_tag, float{}, std::true_type{});
            else launch(go_tag, float{}, std::false_type{});
        } else {
            if (need_dscores) launch(go_tag, __nv_bfloat16{}, std::true_type{});
            else launch(go_tag, __nv_bfloat16{}, std::false_type{});
        }
    };
    if (go.scalar_type() == torch::kBFloat16) dispatch_sc(__nv_bfloat16{});
    else if (go.scalar_type() == torch::kFloat32) dispatch_sc(float{});
    else TORCH_CHECK(false, "grad_out_TD must be bfloat16 or float32");
    return std::make_tuple(dy_pad, grad_scores);
}

std::tuple<torch::Tensor, torch::Tensor> cast_two_weights_bf16(
    const torch::Tensor& w1_in,
    const torch::Tensor& w2_in
) {
    const c10::cuda::CUDAGuard guard(w1_in.device());
    auto w1 = w1_in.contiguous();
    auto w2 = w2_in.contiguous();
    if (w1.scalar_type() == torch::kFloat32 && w2.scalar_type() == torch::kFloat32
        && (w1.numel() & 3) == 0 && (w2.numel() & 3) == 0) {
        auto o1 = torch::empty(w1.sizes(), w1.options().dtype(torch::kBFloat16));
        auto o2 = torch::empty(w2.sizes(), w2.options().dtype(torch::kBFloat16));
        const int64_t n1 = w1.numel();
        const int64_t n2 = w2.numel();
        const int64_t total_vec = (n1 + n2) / 4;
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
        v41_moe_mega::cast_two_fp32_to_bf16_kernel<<<(total_vec + 255) / 256, 256, 0, stream>>>(
            w1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(o1.data_ptr<at::BFloat16>()), n1,
            w2.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(o2.data_ptr<at::BFloat16>()), n2);
        return std::make_tuple(o1, o2);
    }
    return std::make_tuple(w1.to(torch::kBFloat16).contiguous(), w2.to(torch::kBFloat16).contiguous());
}

std::tuple<torch::Tensor, torch::Tensor> cast_and_transpose_weight(const torch::Tensor& w_in) {
    const c10::cuda::CUDAGuard guard(w_in.device());
    auto w = w_in.contiguous();
    const int E = static_cast<int>(w.size(0));
    const int O = static_cast<int>(w.size(1));
    const int I = static_cast<int>(w.size(2));
    auto w_t = torch::empty({E, I, O}, w.options().dtype(torch::kBFloat16));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid((I + 31) / 32, (O + 31) / 32, E);
    dim3 block(32, 8);
    auto* dtp = reinterpret_cast<__nv_bfloat16*>(w_t.data_ptr<at::BFloat16>());
    if (w.scalar_type() == torch::kBFloat16) {
        auto* sp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        v41_moe_mega::cast_and_transpose_3d_kernel<__nv_bfloat16, false><<<grid, block, 0, stream>>>(
            sp, nullptr, dtp, E, O, I);
        return std::make_tuple(w, w_t);
    } else if (w.scalar_type() == torch::kFloat32) {
        auto w_bf = torch::empty({E, O, I}, w.options().dtype(torch::kBFloat16));
        auto* dbp = reinterpret_cast<__nv_bfloat16*>(w_bf.data_ptr<at::BFloat16>());
        v41_moe_mega::cast_and_transpose_3d_kernel<float, true><<<grid, block, 0, stream>>>(
            w.data_ptr<float>(), dbp, dtp, E, O, I);
        return std::make_tuple(w_bf, w_t);
    }
    TORCH_CHECK(false, "weight must be float32 or bfloat16");
}

template <typename out_t, int BM, int BN, int BK, int WM, int WN, int STG, int MIN_BLK>
static void launch_kg_cfg(
    const __nv_bfloat16* ap, const __nv_bfloat16* bp, out_t* dp, const int32_t* mp,
    int E, int M, int N, int align, cudaStream_t stream
) {
    const int mn = (M / BM) * (N / BN);
    const int threads = (BM / WM) * (BN / WN) * 32;
    const size_t smem = static_cast<size_t>(STG) * BK * (BM + BN) * 2;
    if (smem > 48 * 1024) {
        cudaFuncSetAttribute(
            v41_moe_mega::k_grouped_bf16_tn_sm120_kernel<out_t, BM, BN, BK, WM, WN, STG, MIN_BLK>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    }
    v41_moe_mega::k_grouped_bf16_tn_sm120_kernel<out_t, BM, BN, BK, WM, WN, STG, MIN_BLK><<<E * mn, threads, smem, stream>>>(
        ap, bp, dp, mp, E, M, N, align);
}

torch::Tensor k_grouped_bf16_tn_sm120(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const torch::Tensor& meta_E,
    int align,
    bool out_fp32
) {
    const c10::cuda::CUDAGuard guard(A.device());
    const int E = static_cast<int>(meta_E.size(0));
    const int M = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(1));
    TORCH_CHECK((M % 64) == 0 && (N % 64) == 0, "M and N must be multiples of 64");
    auto out = torch::empty({E, M, N}, A.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    auto* ap = reinterpret_cast<const __nv_bfloat16*>(A.data_ptr<at::BFloat16>());
    auto* bp = reinterpret_cast<const __nv_bfloat16*>(B.data_ptr<at::BFloat16>());
    const int32_t* mp = meta_E.data_ptr<int32_t>();

    // Heuristic tuned on RTX PRO 4500 SM120 (82 SMs, 99 KiB SMEM):
    // - M >= 512, N >= 128 (dW13: 512x256): 128x128x64_s3 (96 KiB SMEM, 64 CTAs = 1 wave, 131.1 TFLOPS warm)
    // - M >= 512, N % 128 != 0: 128x64x32_s4 (48 KiB SMEM, 2 CTAs/SM)
    // - Smaller M (dW2: 256x256): 64x64x64_s3 (48 KiB SMEM, 2 CTAs/SM, 128 CTAs, 104.9 TFLOPS warm)
    const bool use_128x128 = (M >= 512) && ((M % 128) == 0) && ((N % 128) == 0);
    const bool use_128x64 = (!use_128x128) && (M >= 512) && ((M % 128) == 0);
    if (out_fp32) {
        if (use_128x128) launch_kg_cfg<float, 128, 128, 64, 32, 64, 3, 1>(ap, bp, out.data_ptr<float>(), mp, E, M, N, align, stream);
        else if (use_128x64) launch_kg_cfg<float, 128, 64, 32, 32, 32, 4, 2>(ap, bp, out.data_ptr<float>(), mp, E, M, N, align, stream);
        else launch_kg_cfg<float, 64, 64, 64, 32, 32, 3, 2>(ap, bp, out.data_ptr<float>(), mp, E, M, N, align, stream);
    } else {
        auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        if (use_128x128) launch_kg_cfg<__nv_bfloat16, 128, 128, 64, 32, 64, 3, 1>(ap, bp, op, mp, E, M, N, align, stream);
        else if (use_128x64) launch_kg_cfg<__nv_bfloat16, 128, 64, 32, 32, 32, 4, 2>(ap, bp, op, mp, E, M, N, align, stream);
        else launch_kg_cfg<__nv_bfloat16, 64, 64, 64, 32, 32, 3, 2>(ap, bp, op, mp, E, M, N, align, stream);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("moe_plan_and_scatter", &moe_plan_and_scatter, "Multi-SM O(N) counting sort + psum plan + fused scatter");
    m.def("moe_scatter_to_pad", &moe_scatter_to_pad, "Scatter [T, D] to [mpad, D] bf16");
    m.def("moe_swiglu_weight_fwd", &moe_swiglu_weight_fwd, "Padded-resident LimitedSwiGLU + pre-W2 weighting fwd");
    m.def("moe_swiglu_weight_bwd", &moe_swiglu_weight_bwd, "Padded-resident LimitedSwiGLU + pre-W2 weighting bwd");
    m.def("moe_gather_sum", &moe_gather_sum, "Atomic-free deterministic gather-sum unpermute");
    m.def("moe_post_combine_bwd", &moe_post_combine_bwd, "Post-W2 weighted combine backward");
    m.def("cast_two_weights_bf16", &cast_two_weights_bf16, "Fused fp32->bf16 cast for (w13, w2)");
    m.def("cast_and_transpose_weight", &cast_and_transpose_weight, "Fused cast + 3D transpose for K-major bwd");
    m.def("k_grouped_bf16_tn_sm120", &k_grouped_bf16_tn_sm120, "Zero-transpose SM120 K-grouped BF16 TN GEMM");
}
"""


def _get_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    src_hash = hashlib.sha256((_CUDA_KERNEL_SRC + _CPP_WRAPPER_SRC).encode()).hexdigest()[:12]
    build_root = os.environ.get(
        "V41_MOE_MEGA_CACHE_DIR",
        os.path.join(os.environ.get("TMPDIR", tempfile.gettempdir()), f"v41_moe_mega_ext_{src_hash}"),
    )
    os.makedirs(build_root, exist_ok=True)
    major, minor = torch.cuda.get_device_capability() if torch.cuda.is_available() else (12, 0)
    arch_flag = (
        f"-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a"
        if major >= 9
        else f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
    )
    _EXT = load_inline(
        name=f"v41_moe_mega_ext_{src_hash}",
        cpp_sources="",
        cuda_sources=_CUDA_KERNEL_SRC + "\n" + _CPP_WRAPPER_SRC,
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", arch_flag],
        build_directory=build_root,
        with_cuda=True,
        verbose=False,
    )
    return _EXT


def _ensure_align(align: int) -> None:
    if align not in (32, 64, 128):
        raise ValueError(f"Unsupported DeepGEMM alignment {align}; expected 32, 64, or 128")
    if deep_gemm.get_mk_alignment_for_contiguous_layout() != align:
        deep_gemm.set_mk_alignment_for_contiguous_layout(align)


def compute_mpad(N: int, E: int, align: int) -> int:
    """Tight static upper bound on DeepGEMM psum padded rows (divisible by align)."""
    return ((N + align - 1) // align + E - 1) * align


def _k_grouped_dw(ext, a_pad: torch.Tensor, b_pad: torch.Tensor, meta_E: torch.Tensor, align: int, target_dtype: torch.dtype):
    """Compute dW[g] = A_g^T @ B_g using zero-transpose SM120 kernel (or DeepGEMM if M/N not div by 64)."""
    E = meta_E.size(0)
    M = a_pad.size(1)
    N = b_pad.size(1)
    out_fp32 = target_dtype != torch.bfloat16
    if (M % 64 == 0) and (N % 64 == 0):
        dW = ext.k_grouped_bf16_tn_sm120(a_pad, b_pad, meta_E, align, out_fp32)
        return dW if dW.dtype == target_dtype else dW.to(target_dtype)
    dw_dtype = target_dtype if target_dtype in (torch.bfloat16, torch.float32) else torch.float32
    dW = torch.empty((E, M, N), dtype=dw_dtype, device=a_pad.device)
    deep_gemm.k_grouped_bf16_gemm_tn_contiguous(a_pad, b_pad, dW, None, meta_E, None, use_psum_layout=True)
    return dW if dW.dtype == target_dtype else dW.to(target_dtype)


class MoEMegaFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        swiglu_limit: float,
        absorb_router_scores: bool,
        align: int,
    ) -> torch.Tensor:
        ext = _get_ext()
        _ensure_align(align)

        T, D = x_TD.shape
        K = topk_expert_ids_TK.shape[1]
        if T == 0:
            ctx.empty = True
            ctx.x_dtype = x_TD.dtype
            ctx.scores_shape = topk_scores_TK.shape
            ctx.scores_dtype = topk_scores_TK.dtype
            ctx.w13_shape = w13_weight.shape
            ctx.w13_dtype = w13_weight.dtype
            ctx.w2_shape = w2_weight.shape
            ctx.w2_dtype = w2_weight.dtype
            return torch.empty_like(x_TD)
        ctx.empty = False
        N = T * K
        w13_EOI = w13_weight.flatten(1, -2)  # [E, 2F, D]
        w2_EOI = w2_weight.flatten(1, -2)    # [E, D, F]
        E, two_F, D_w13 = w13_EOI.shape
        F_dim = two_F // 2
        if D_w13 != D or w2_EOI.shape != (E, D, F_dim):
            raise ValueError(
                f"Shape mismatch: x={tuple(x_TD.shape)} w13={tuple(w13_EOI.shape)} w2={tuple(w2_EOI.shape)}"
            )

        mpad = compute_mpad(N, E, align)
        device = x_TD.device
        expected_m = max(align, N // E)

        # At align <= 64, DeepGEMM SM120 m_grouped_nn (MN-major B) is ~3.5x slower than
        # m_grouped_nt on transposed K-major weights; precompute w_T in one fused cast+transpose.
        use_transposed_bwd_w = align < 128
        do_fwd_overlap = OVERLAP_STREAMS and (
            use_transposed_bwd_w or w13_EOI.dtype != torch.bfloat16 or w2_EOI.dtype != torch.bfloat16
        )
        if do_fwd_overlap:
            s0 = torch.cuda.current_stream(device)
            s1 = _get_side_stream(device)
            ev_in = torch.cuda.Event()
            ev_in.record(s0)
            s1.wait_event(ev_in)
            with torch.cuda.stream(s1):
                w13_EOI.record_stream(s1)
                w2_EOI.record_stream(s1)
                if use_transposed_bwd_w:
                    w13_bf16, w13_t_bf16 = ext.cast_and_transpose_weight(w13_EOI)
                    w2_bf16, w2_t_bf16 = ext.cast_and_transpose_weight(w2_EOI)
                else:
                    w13_bf16, w2_bf16 = ext.cast_two_weights_bf16(w13_EOI, w2_EOI)
                    w13_t_bf16, w2_t_bf16 = w13_bf16, w2_bf16
                ev_w = torch.cuda.Event()
                ev_w.record(s1)
            # 1) Multi-SM O(N) counting sort + psum meta_E + fused scatter runs in parallel on s0
            x_pad, meta_E, tok_to_slot, slot_to_tk = ext.moe_plan_and_scatter(
                x_TD, topk_expert_ids_TK, E, align, mpad
            )
            s0.wait_event(ev_w)
            w13_bf16.record_stream(s0)
            w2_bf16.record_stream(s0)
            if use_transposed_bwd_w:
                w13_t_bf16.record_stream(s0)
                w2_t_bf16.record_stream(s0)
        else:
            if use_transposed_bwd_w:
                w13_bf16, w13_t_bf16 = ext.cast_and_transpose_weight(w13_EOI)
                w2_bf16, w2_t_bf16 = ext.cast_and_transpose_weight(w2_EOI)
            else:
                w13_bf16, w2_bf16 = ext.cast_two_weights_bf16(w13_EOI, w2_EOI)
                w13_t_bf16, w2_t_bf16 = w13_bf16, w2_bf16
            x_pad, meta_E, tok_to_slot, slot_to_tk = ext.moe_plan_and_scatter(
                x_TD, topk_expert_ids_TK, E, align, mpad
            )

        # 2) w13 in padded layout: [mpad, D] @ [E, 2F, D]^T -> [mpad, 2F]
        gate_up_pad = torch.empty((mpad, two_F), dtype=torch.bfloat16, device=device)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            x_pad,
            w13_bf16,
            gate_up_pad,
            meta_E,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=expected_m,
        )

        # 3) Fused LimitedSwiGLU (+ pre-W2 router score weighting if enabled) in padded layout
        scores_flat = topk_scores_TK.contiguous().view(-1)
        h_pad = ext.moe_swiglu_weight_fwd(
            gate_up_pad, slot_to_tk, scores_flat, float(swiglu_limit), bool(absorb_router_scores)
        )

        # 4) w2 in padded layout: [mpad, F] @ [E, D, F]^T -> [mpad, D]
        y_pad = torch.empty((mpad, D), dtype=torch.bfloat16, device=device)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            h_pad,
            w2_bf16,
            y_pad,
            meta_E,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=expected_m,
        )

        # 5) Atomic-free deterministic gather-sum unpermute: [mpad, D] -> [T, D]
        out_fp32 = x_TD.dtype == torch.float32
        out_TD = ext.moe_gather_sum(
            y_pad, tok_to_slot, scores_flat, T, K, out_fp32, not bool(absorb_router_scores)
        )

        if absorb_router_scores:
            ctx.save_for_backward(
                x_pad, gate_up_pad, h_pad, w13_t_bf16, w2_t_bf16, meta_E, tok_to_slot, slot_to_tk, scores_flat
            )
        else:
            ctx.save_for_backward(
                x_pad, gate_up_pad, h_pad, y_pad, w13_t_bf16, w2_t_bf16, meta_E, tok_to_slot, slot_to_tk, scores_flat
            )
        ctx.T = T
        ctx.D = D
        ctx.K = K
        ctx.E = E
        ctx.F_dim = F_dim
        ctx.mpad = mpad
        ctx.align = align
        ctx.expected_m = expected_m
        ctx.use_transposed_bwd_w = use_transposed_bwd_w
        ctx.swiglu_limit = float(swiglu_limit)
        ctx.absorb_router_scores = bool(absorb_router_scores)
        ctx.x_dtype = x_TD.dtype
        ctx.scores_shape = topk_scores_TK.shape
        ctx.w13_shape = w13_weight.shape
        ctx.w2_shape = w2_weight.shape
        ctx.w13_dtype = w13_weight.dtype
        ctx.w2_dtype = w2_weight.dtype
        return out_TD

    @staticmethod
    def backward(ctx, grad_out_TD: torch.Tensor):
        if getattr(ctx, "empty", False):
            dev = grad_out_TD.device
            gx = torch.empty_like(grad_out_TD) if ctx.needs_input_grad[0] else None
            gs = torch.zeros(ctx.scores_shape, dtype=ctx.scores_dtype, device=dev) if ctx.needs_input_grad[1] else None
            gw13 = torch.zeros(ctx.w13_shape, dtype=ctx.w13_dtype, device=dev) if ctx.needs_input_grad[3] else None
            gw2 = torch.zeros(ctx.w2_shape, dtype=ctx.w2_dtype, device=dev) if ctx.needs_input_grad[4] else None
            return gx, gs, None, gw13, gw2, None, None, None
        ext = _get_ext()
        _ensure_align(ctx.align)

        if ctx.absorb_router_scores:
            x_pad, gate_up_pad, h_pad, w13_bwd, w2_bwd, meta_E, tok_to_slot, slot_to_tk, scores_flat = (
                ctx.saved_tensors
            )
            y_pad = None
        else:
            x_pad, gate_up_pad, h_pad, y_pad, w13_bwd, w2_bwd, meta_E, tok_to_slot, slot_to_tk, scores_flat = (
                ctx.saved_tensors
            )

        T, D, K, E, F_dim, mpad = ctx.T, ctx.D, ctx.K, ctx.E, ctx.F_dim, ctx.mpad
        device = grad_out_TD.device
        need_dx = ctx.needs_input_grad[0]
        need_dscores = ctx.needs_input_grad[1]
        need_dw13 = ctx.needs_input_grad[3]
        need_dw2 = ctx.needs_input_grad[4]

        # 1) Scatter grad_out_TD [T, D] -> dy_pad [mpad, D] bf16
        grad_scores_flat = None
        if ctx.absorb_router_scores:
            dy_pad = ext.moe_scatter_to_pad(grad_out_TD, tok_to_slot, K, mpad)
        else:
            dy_pad, grad_scores_flat = ext.moe_post_combine_bwd(
                grad_out_TD, y_pad, tok_to_slot, scores_flat, K, mpad, need_dscores
            )

        # 2) w2 backward: dH_pad = dy_pad @ w2 (s0) overlapped with dW2 = dy_pad^T @ h_pad (s1)
        do_bwd_overlap = OVERLAP_STREAMS and (need_dw2 or need_dw13) and (need_dx or need_dscores or need_dw13)
        s0 = torch.cuda.current_stream(device) if do_bwd_overlap else None
        s1 = _get_side_stream(device) if do_bwd_overlap else None

        grad_w2 = None
        if do_bwd_overlap and need_dw2:
            ev_dy = torch.cuda.Event()
            ev_dy.record(s0)
            s1.wait_event(ev_dy)
            with torch.cuda.stream(s1):
                dy_pad.record_stream(s1)
                h_pad.record_stream(s1)
                meta_E.record_stream(s1)
                grad_w2 = _k_grouped_dw(ext, dy_pad, h_pad, meta_E, ctx.align, ctx.w2_dtype).view(ctx.w2_shape)

        dh_pad = None
        if need_dx or need_dscores or need_dw13:
            dh_pad = torch.empty((mpad, F_dim), dtype=torch.bfloat16, device=device)
            if ctx.use_transposed_bwd_w:
                deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                    dy_pad, w2_bwd, dh_pad, meta_E,
                    use_psum_layout=True, ensure_zero_padding=False,
                    expected_m_for_psum_layout=ctx.expected_m,
                )
            else:
                deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
                    dy_pad, w2_bwd, dh_pad, meta_E,
                    use_psum_layout=True, ensure_zero_padding=False,
                )

        if (not do_bwd_overlap) and need_dw2:
            grad_w2 = _k_grouped_dw(ext, dy_pad, h_pad, meta_E, ctx.align, ctx.w2_dtype).view(ctx.w2_shape)

        # 3) Fused LimitedSwiGLU (+ pre-W2 score) backward in padded layout
        dgu_pad = None
        if need_dx or need_dw13 or (ctx.absorb_router_scores and need_dscores):
            dgu_pad, gs = ext.moe_swiglu_weight_bwd(
                dh_pad,
                gate_up_pad,
                slot_to_tk,
                scores_flat,
                ctx.swiglu_limit,
                ctx.absorb_router_scores,
                ctx.absorb_router_scores and need_dscores,
            )
            if ctx.absorb_router_scores and need_dscores:
                grad_scores_flat = gs

        # 4) w13 backward: dX_pad -> grad_x (s0) overlapped with dW13 = dgu_pad^T @ x_pad (s1)
        grad_w13 = None
        if do_bwd_overlap and need_dw13:
            ev_dgu = torch.cuda.Event()
            ev_dgu.record(s0)
            s1.wait_event(ev_dgu)
            with torch.cuda.stream(s1):
                dgu_pad.record_stream(s1)
                x_pad.record_stream(s1)
                meta_E.record_stream(s1)
                grad_w13 = _k_grouped_dw(ext, dgu_pad, x_pad, meta_E, ctx.align, ctx.w13_dtype).view(ctx.w13_shape)

        grad_x = None
        if need_dx:
            dx_pad = torch.empty((mpad, D), dtype=torch.bfloat16, device=device)
            if ctx.use_transposed_bwd_w:
                deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                    dgu_pad, w13_bwd, dx_pad, meta_E,
                    use_psum_layout=True, ensure_zero_padding=False,
                    expected_m_for_psum_layout=ctx.expected_m,
                )
            else:
                deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
                    dgu_pad, w13_bwd, dx_pad, meta_E,
                    use_psum_layout=True, ensure_zero_padding=False,
                )
            # 5) Atomic-free deterministic gather-sum: dx_pad -> grad_x_TD [T, D]
            grad_x = ext.moe_gather_sum(
                dx_pad, tok_to_slot, scores_flat, T, K, ctx.x_dtype == torch.float32, False
            )

        if (not do_bwd_overlap) and need_dw13:
            grad_w13 = _k_grouped_dw(ext, dgu_pad, x_pad, meta_E, ctx.align, ctx.w13_dtype).view(ctx.w13_shape)

        if do_bwd_overlap:
            ev_dw = torch.cuda.Event()
            ev_dw.record(s1)
            s0.wait_event(ev_dw)
            if grad_w2 is not None:
                grad_w2.record_stream(s0)
            if grad_w13 is not None:
                grad_w13.record_stream(s0)

        grad_scores = grad_scores_flat.view(ctx.scores_shape) if (need_dscores and grad_scores_flat is not None) else None
        return grad_x, grad_scores, None, grad_w13, grad_w2, None, None, None


def moe_mega_forward(
    x_TD: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    swiglu_limit: float | None = 10.0,
    absorb_router_scores: bool = True,
    align: int | None = None,
) -> torch.Tensor:
    """Functional entry point for DKA Mega-Dataflow MoE."""
    eff_align = ALIGN if align is None else int(align)
    lim = float("inf") if swiglu_limit is None else float(swiglu_limit)
    return MoEMegaFunction.apply(
        x_TD,
        topk_scores_TK,
        topk_expert_ids_TK,
        w13_weight,
        w2_weight,
        lim,
        bool(absorb_router_scores),
        eff_align,
    )


def install_v41_moe_mega(align: int | None = None) -> None:
    """Monkeypatch RoutedExperts.forward with the DKA Mega-Dataflow MoE."""
    global ALIGN
    if align is not None:
        ALIGN = int(align)
    _ensure_align(ALIGN)
    _get_ext()  # pre-compile extension before any CUDA Graph capture
    if torch.cuda.is_available():
        _get_side_stream(torch.device("cuda", torch.cuda.current_device()))

    from torchtitan.models.common.activation import SwiGLU
    from torchtitan.models.common.moe.moe import RoutedExperts

    target_classes = [RoutedExperts]
    try:
        import torchtitan_npu.patches.torchtitan.models.common.moe as npu_moe

        cls = getattr(npu_moe, "_RouterScoreAbsorbingRoutedExperts", None)
        if cls is not None and cls not in target_classes:
            target_classes.append(cls)
    except Exception:
        pass

    for cls in target_classes:
        if getattr(cls, "_v41_moe_mega", False):
            continue
        orig_forward = cls.forward

        def _make_forward(_orig):
            def _forward(
                self,
                x_TD: torch.Tensor,
                topk_scores_TK: torch.Tensor,
                topk_expert_ids_TK: torch.Tensor,
                num_local_tokens_per_expert_E: torch.Tensor,
                *,
                padding_mask_T: torch.Tensor | None = None,
            ) -> torch.Tensor:
                dispatcher = self.token_dispatcher
                ep_mesh = getattr(dispatcher, "ep_mesh", None)
                can_mega = (
                    x_TD.is_cuda
                    and ep_mesh is None
                    and self.output_postprocess is None
                    and isinstance(self.activation_fn, SwiGLU)
                    and x_TD.dtype in (torch.bfloat16, torch.float32)
                    and topk_scores_TK.dtype in (torch.float32, torch.bfloat16)
                )
                if not can_mega:
                    return _orig(
                        self,
                        x_TD,
                        topk_scores_TK,
                        topk_expert_ids_TK,
                        num_local_tokens_per_expert_E,
                        padding_mask_T=padding_mask_T,
                    )
                del padding_mask_T, num_local_tokens_per_expert_E
                swiglu_limit = getattr(self.activation_fn, "swiglu_limit", None)
                absorb = bool(getattr(dispatcher, "absorb_router_scores", False))
                return moe_mega_forward(
                    x_TD,
                    topk_scores_TK,
                    topk_expert_ids_TK,
                    self.w13.weight,
                    self.w2.weight,
                    swiglu_limit=swiglu_limit,
                    absorb_router_scores=absorb,
                    align=ALIGN,
                )

            return _forward

        cls._v41_moe_mega_orig_forward = orig_forward
        cls.forward = _make_forward(orig_forward)
        cls._v41_moe_mega = True

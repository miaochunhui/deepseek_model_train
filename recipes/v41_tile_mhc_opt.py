"""SM120 SOL-fused mHC Pre forward + backward kernels for DeepSeek-V4.1.

Provides ``HcPreTileDeepGEMMOpt`` (drop-in replacement with the same ``.apply``
signature as ``HcPreTileDeepGEMM``) and ``install_tile_mhc_opt()`` /
``uninstall_tile_mhc_opt()``, plus standalone Triton primitives:

- ``sinkhorn_fwd`` / ``sinkhorn_bwd``: register-resident Triton Sinkhorn
  for ``M = 4`` (16 floats per token entirely in registers, 5-segment x 4-step
  checkpointed loop for ``repeat = 20``, zero SMEM, zero barriers, zero spills).
- ``hcpre_dx_apply_bwd``: single-pass fused Triton kernel reading ``x`` [T,M,D]
  bf16 and ``grad_y`` [T,D] bf16 once and writing ``x_grad`` [T,M,D] bf16 and
  ``grad_pre_mix`` [T,M] fp32 (eliminates ``zeros_like``, ``x.float()``,
  SIMT SGEMM, ``addcmul_``, ``float+add+cast``, and ``mhc_pre_apply_mix_bwd``).
- ``hcpre_dfn_bwd``: split-T Tensor-Core Triton kernel computing
  ``d_fn = d_out_mul.T @ x`` [N,K] fp32 directly from bf16 ``x`` without
  materializing ``x.float()`` in HBM.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

__all__ = [
    "HcPreTileDeepGEMMOpt",
    "install_tile_mhc_opt",
    "uninstall_tile_mhc_opt",
    "sinkhorn_fwd",
    "sinkhorn_bwd",
    "hcpre_dx_apply_bwd",
    "hcpre_dfn_bwd",
]


def _pow2_ge(n: int) -> int:
    return 1 << max(0, int(math.ceil(math.log2(max(int(n), 1)))))


# ---------------------------------------------------------------------------
# 1. Register-resident M=4 Sinkhorn forward & backward Triton helpers/kernels
# ---------------------------------------------------------------------------


@triton.jit
def _rcp_fast(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _row_norm_4x4(
    a00, a01, a02, a03,
    a10, a11, a12, a13,
    a20, a21, a22, a23,
    a30, a31, a32, a33,
    eps,
):
    r0 = a00 + a01 + a02 + a03 + eps
    r1 = a10 + a11 + a12 + a13 + eps
    r2 = a20 + a21 + a22 + a23 + eps
    r3 = a30 + a31 + a32 + a33 + eps
    rr0 = _rcp_fast(r0)
    rr1 = _rcp_fast(r1)
    rr2 = _rcp_fast(r2)
    rr3 = _rcp_fast(r3)
    return (
        a00 * rr0, a01 * rr0, a02 * rr0, a03 * rr0,
        a10 * rr1, a11 * rr1, a12 * rr1, a13 * rr1,
        a20 * rr2, a21 * rr2, a22 * rr2, a23 * rr2,
        a30 * rr3, a31 * rr3, a32 * rr3, a33 * rr3,
        r0, r1, r2, r3,
        rr0, rr1, rr2, rr3,
    )


@triton.jit
def _col_norm_4x4(
    a00, a01, a02, a03,
    a10, a11, a12, a13,
    a20, a21, a22, a23,
    a30, a31, a32, a33,
    eps,
):
    c0 = a00 + a10 + a20 + a30 + eps
    c1 = a01 + a11 + a21 + a31 + eps
    c2 = a02 + a12 + a22 + a32 + eps
    c3 = a03 + a13 + a23 + a33 + eps
    rc0 = _rcp_fast(c0)
    rc1 = _rcp_fast(c1)
    rc2 = _rcp_fast(c2)
    rc3 = _rcp_fast(c3)
    return (
        a00 * rc0, a01 * rc1, a02 * rc2, a03 * rc3,
        a10 * rc0, a11 * rc1, a12 * rc2, a13 * rc3,
        a20 * rc0, a21 * rc1, a22 * rc2, a23 * rc3,
        a30 * rc0, a31 * rc1, a32 * rc2, a33 * rc3,
        c0, c1, c2, c3,
        rc0, rc1, rc2, rc3,
    )


@triton.jit
def _col_bwd_4x4(
    g00, g01, g02, g03,
    g10, g11, g12, g13,
    g20, g21, g22, g23,
    g30, g31, g32, g33,
    a00, a01, a02, a03,
    a10, a11, a12, a13,
    a20, a21, a22, a23,
    a30, a31, a32, a33,
    c0, c1, c2, c3,
):
    d0 = g00 * a00 + g10 * a10 + g20 * a20 + g30 * a30
    d1 = g01 * a01 + g11 * a11 + g21 * a21 + g31 * a31
    d2 = g02 * a02 + g12 * a12 + g22 * a22 + g32 * a32
    d3 = g03 * a03 + g13 * a13 + g23 * a23 + g33 * a33
    rc0 = _rcp_fast(c0)
    rc1 = _rcp_fast(c1)
    rc2 = _rcp_fast(c2)
    rc3 = _rcp_fast(c3)
    return (
        (g00 - d0) * rc0, (g01 - d1) * rc1, (g02 - d2) * rc2, (g03 - d3) * rc3,
        (g10 - d0) * rc0, (g11 - d1) * rc1, (g12 - d2) * rc2, (g13 - d3) * rc3,
        (g20 - d0) * rc0, (g21 - d1) * rc1, (g22 - d2) * rc2, (g23 - d3) * rc3,
        (g30 - d0) * rc0, (g31 - d1) * rc1, (g32 - d2) * rc2, (g33 - d3) * rc3,
        a00 * c0, a01 * c1, a02 * c2, a03 * c3,
        a10 * c0, a11 * c1, a12 * c2, a13 * c3,
        a20 * c0, a21 * c1, a22 * c2, a23 * c3,
        a30 * c0, a31 * c1, a32 * c2, a33 * c3,
    )


@triton.jit
def _row_bwd_4x4(
    g00, g01, g02, g03,
    g10, g11, g12, g13,
    g20, g21, g22, g23,
    g30, g31, g32, g33,
    a00, a01, a02, a03,
    a10, a11, a12, a13,
    a20, a21, a22, a23,
    a30, a31, a32, a33,
    r0, r1, r2, r3,
):
    d0 = g00 * a00 + g01 * a01 + g02 * a02 + g03 * a03
    d1 = g10 * a10 + g11 * a11 + g12 * a12 + g13 * a13
    d2 = g20 * a20 + g21 * a21 + g22 * a22 + g23 * a23
    d3 = g30 * a30 + g31 * a31 + g32 * a32 + g33 * a33
    rr0 = _rcp_fast(r0)
    rr1 = _rcp_fast(r1)
    rr2 = _rcp_fast(r2)
    rr3 = _rcp_fast(r3)
    return (
        (g00 - d0) * rr0, (g01 - d0) * rr0, (g02 - d0) * rr0, (g03 - d0) * rr0,
        (g10 - d1) * rr1, (g11 - d1) * rr1, (g12 - d1) * rr1, (g13 - d1) * rr1,
        (g20 - d2) * rr2, (g21 - d2) * rr2, (g22 - d2) * rr2, (g23 - d2) * rr2,
        (g30 - d3) * rr3, (g31 - d3) * rr3, (g32 - d3) * rr3, (g33 - d3) * rr3,
        a00 * r0, a01 * r0, a02 * r0, a03 * r0,
        a10 * r1, a11 * r1, a12 * r1, a13 * r1,
        a20 * r2, a21 * r2, a22 * r2, a23 * r2,
        a30 * r3, a31 * r3, a32 * r3, a33 * r3,
    )


@triton.jit
def _sinkhorn_fwd_4x4_inline(
    x00, x01, x02, x03,
    x10, x11, x12, x13,
    x20, x21, x22, x23,
    x30, x31, x32, x33,
    eps,
    REPEAT: tl.constexpr,
):
    rm0 = tl.maximum(tl.maximum(x00, x01), tl.maximum(x02, x03))
    rm1 = tl.maximum(tl.maximum(x10, x11), tl.maximum(x12, x13))
    rm2 = tl.maximum(tl.maximum(x20, x21), tl.maximum(x22, x23))
    rm3 = tl.maximum(tl.maximum(x30, x31), tl.maximum(x32, x33))

    e00 = tl.exp(x00 - rm0); e01 = tl.exp(x01 - rm0); e02 = tl.exp(x02 - rm0); e03 = tl.exp(x03 - rm0)
    e10 = tl.exp(x10 - rm1); e11 = tl.exp(x11 - rm1); e12 = tl.exp(x12 - rm1); e13 = tl.exp(x13 - rm1)
    e20 = tl.exp(x20 - rm2); e21 = tl.exp(x21 - rm2); e22 = tl.exp(x22 - rm2); e23 = tl.exp(x23 - rm2)
    e30 = tl.exp(x30 - rm3); e31 = tl.exp(x31 - rm3); e32 = tl.exp(x32 - rm3); e33 = tl.exp(x33 - rm3)

    rs0 = _rcp_fast(e00 + e01 + e02 + e03)
    rs1 = _rcp_fast(e10 + e11 + e12 + e13)
    rs2 = _rcp_fast(e20 + e21 + e22 + e23)
    rs3 = _rcp_fast(e30 + e31 + e32 + e33)

    a00 = e00 * rs0 + eps; a01 = e01 * rs0 + eps; a02 = e02 * rs0 + eps; a03 = e03 * rs0 + eps
    a10 = e10 * rs1 + eps; a11 = e11 * rs1 + eps; a12 = e12 * rs1 + eps; a13 = e13 * rs1 + eps
    a20 = e20 * rs2 + eps; a21 = e21 * rs2 + eps; a22 = e22 * rs2 + eps; a23 = e23 * rs2 + eps
    a30 = e30 * rs3 + eps; a31 = e31 * rs3 + eps; a32 = e32 * rs3 + eps; a33 = e33 * rs3 + eps

    a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, _, _, _, _, _, _, _, _ = _col_norm_4x4(
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
    )
    for _ in range(REPEAT - 1):
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, _, _, _, _, _, _, _, _ = _row_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, _, _, _, _, _, _, _, _ = _col_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )
    return a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33


@triton.jit
def _sinkhorn_bwd_4x4_20_inline(
    x00, x01, x02, x03,
    x10, x11, x12, x13,
    x20, x21, x22, x23,
    x30, x31, x32, x33,
    g00, g01, g02, g03,
    g10, g11, g12, g13,
    g20, g21, g22, g23,
    g30, g31, g32, g33,
    eps,
    BLOCK_T: tl.constexpr,
):
    """5-segment x 4-step register-checkpointed Sinkhorn backward (20 iters).

    Uses a single runtime loop over the 5 segments so IR stays compact
    (~1-2s compile, zero SMEM, zero syncs, zero spills).
    """
    rm0 = tl.maximum(tl.maximum(x00, x01), tl.maximum(x02, x03))
    rm1 = tl.maximum(tl.maximum(x10, x11), tl.maximum(x12, x13))
    rm2 = tl.maximum(tl.maximum(x20, x21), tl.maximum(x22, x23))
    rm3 = tl.maximum(tl.maximum(x30, x31), tl.maximum(x32, x33))

    e00 = tl.exp(x00 - rm0); e01 = tl.exp(x01 - rm0); e02 = tl.exp(x02 - rm0); e03 = tl.exp(x03 - rm0)
    e10 = tl.exp(x10 - rm1); e11 = tl.exp(x11 - rm1); e12 = tl.exp(x12 - rm1); e13 = tl.exp(x13 - rm1)
    e20 = tl.exp(x20 - rm2); e21 = tl.exp(x21 - rm2); e22 = tl.exp(x22 - rm2); e23 = tl.exp(x23 - rm2)
    e30 = tl.exp(x30 - rm3); e31 = tl.exp(x31 - rm3); e32 = tl.exp(x32 - rm3); e33 = tl.exp(x33 - rm3)

    rs0 = _rcp_fast(e00 + e01 + e02 + e03)
    rs1 = _rcp_fast(e10 + e11 + e12 + e13)
    rs2 = _rcp_fast(e20 + e21 + e22 + e23)
    rs3 = _rcp_fast(e30 + e31 + e32 + e33)

    s00 = e00 * rs0; s01 = e01 * rs0; s02 = e02 * rs0; s03 = e03 * rs0
    s10 = e10 * rs1; s11 = e11 * rs1; s12 = e12 * rs1; s13 = e13 * rs1
    s20 = e20 * rs2; s21 = e21 * rs2; s22 = e22 * rs2; s23 = e23 * rs2
    s30 = e30 * rs3; s31 = e31 * rs3; s32 = e32 * rs3; s33 = e33 * rs3

    a00 = s00 + eps; a01 = s01 + eps; a02 = s02 + eps; a03 = s03 + eps
    a10 = s10 + eps; a11 = s11 + eps; a12 = s12 + eps; a13 = s13 + eps
    a20 = s20 + eps; a21 = s21 + eps; a22 = s22 + eps; a23 = s23 + eps
    a30 = s30 + eps; a31 = s31 + eps; a32 = s32 + eps; a33 = s33 + eps

    ones = tl.full([BLOCK_T], 1.0, dtype=tl.float32)
    u0 = ones; u1 = ones; u2 = ones; u3 = ones
    a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, _, _, _, _, rc0, rc1, rc2, rc3 = _col_norm_4x4(
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
    )
    v0 = rc0; v1 = rc1; v2 = rc2; v3 = rc3

    u1_0 = ones; u1_1 = ones; u1_2 = ones; u1_3 = ones
    v1_0 = ones; v1_1 = ones; v1_2 = ones; v1_3 = ones
    u2_0 = ones; u2_1 = ones; u2_2 = ones; u2_3 = ones
    v2_0 = ones; v2_1 = ones; v2_2 = ones; v2_3 = ones
    u3_0 = ones; u3_1 = ones; u3_2 = ones; u3_3 = ones
    v3_0 = ones; v3_1 = ones; v3_2 = ones; v3_3 = ones
    u4_0 = ones; u4_1 = ones; u4_2 = ones; u4_3 = ones
    v4_0 = ones; v4_1 = ones; v4_2 = ones; v4_3 = ones

    for it in range(1, 16):
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, _, _, _, _, rr0, rr1, rr2, rr3 = _row_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )
        u0 *= rr0; u1 *= rr1; u2 *= rr2; u3 *= rr3
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, _, _, _, _, rc0, rc1, rc2, rc3 = _col_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )
        v0 *= rc0; v1 *= rc1; v2 *= rc2; v3 *= rc3
        if it == 3:
            u1_0 = u0; u1_1 = u1; u1_2 = u2; u1_3 = u3
            v1_0 = v0; v1_1 = v1; v1_2 = v2; v1_3 = v3
        if it == 7:
            u2_0 = u0; u2_1 = u1; u2_2 = u2; u2_3 = u3
            v2_0 = v0; v2_1 = v1; v2_2 = v2; v2_3 = v3
        if it == 11:
            u3_0 = u0; u3_1 = u1; u3_2 = u2; u3_3 = u3
            v3_0 = v0; v3_1 = v1; v3_2 = v2; v3_3 = v3
        if it == 15:
            u4_0 = u0; u4_1 = u1; u4_2 = u2; u4_3 = u3
            v4_0 = v0; v4_1 = v1; v4_2 = v2; v4_3 = v3

    for rev in range(5):
        if rev == 0:
            cu0 = u4_0; cu1 = u4_1; cu2 = u4_2; cu3 = u4_3
            cv0 = v4_0; cv1 = v4_1; cv2 = v4_2; cv3 = v4_3
        elif rev == 1:
            cu0 = u3_0; cu1 = u3_1; cu2 = u3_2; cu3 = u3_3
            cv0 = v3_0; cv1 = v3_1; cv2 = v3_2; cv3 = v3_3
        elif rev == 2:
            cu0 = u2_0; cu1 = u2_1; cu2 = u2_2; cu3 = u2_3
            cv0 = v2_0; cv1 = v2_1; cv2 = v2_2; cv3 = v2_3
        elif rev == 3:
            cu0 = u1_0; cu1 = u1_1; cu2 = u1_2; cu3 = u1_3
            cv0 = v1_0; cv1 = v1_1; cv2 = v1_2; cv3 = v1_3
        else:
            cu0 = ones; cu1 = ones; cu2 = ones; cu3 = ones
            cv0 = ones; cv1 = ones; cv2 = ones; cv3 = ones

        a00 = (s00 + eps) * cu0 * cv0; a01 = (s01 + eps) * cu0 * cv1; a02 = (s02 + eps) * cu0 * cv2; a03 = (s03 + eps) * cu0 * cv3
        a10 = (s10 + eps) * cu1 * cv0; a11 = (s11 + eps) * cu1 * cv1; a12 = (s12 + eps) * cu1 * cv2; a13 = (s13 + eps) * cu1 * cv3
        a20 = (s20 + eps) * cu2 * cv0; a21 = (s21 + eps) * cu2 * cv1; a22 = (s22 + eps) * cu2 * cv2; a23 = (s23 + eps) * cu2 * cv3
        a30 = (s30 + eps) * cu3 * cv0; a31 = (s31 + eps) * cu3 * cv1; a32 = (s32 + eps) * cu3 * cv2; a33 = (s33 + eps) * cu3 * cv3

        r0_0 = ones; r0_1 = ones; r0_2 = ones; r0_3 = ones
        if rev < 4:
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, r0_0, r0_1, r0_2, r0_3, _, _, _, _ = _row_norm_4x4(
                a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
            )
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, c0_0, c0_1, c0_2, c0_3, _, _, _, _ = _col_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, r1_0, r1_1, r1_2, r1_3, _, _, _, _ = _row_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, c1_0, c1_1, c1_2, c1_3, _, _, _, _ = _col_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, r2_0, r2_1, r2_2, r2_3, _, _, _, _ = _row_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, c2_0, c2_1, c2_2, c2_3, _, _, _, _ = _col_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, r3_0, r3_1, r3_2, r3_3, _, _, _, _ = _row_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, c3_0, c3_1, c3_2, c3_3, _, _, _, _ = _col_norm_4x4(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33, eps
        )

        g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33, a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33 = _col_bwd_4x4(
            g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33,
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33,
            c3_0, c3_1, c3_2, c3_3,
        )
        g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33, a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33 = _row_bwd_4x4(
            g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33,
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33,
            r3_0, r3_1, r3_2, r3_3,
        )
        g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33, a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33 = _col_bwd_4x4(
            g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33,
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33,
            c2_0, c2_1, c2_2, c2_3,
        )
        g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33, a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33 = _row_bwd_4x4(
            g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33,
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33,
            r2_0, r2_1, r2_2, r2_3,
        )
        g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33, a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33 = _col_bwd_4x4(
            g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33,
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33,
            c1_0, c1_1, c1_2, c1_3,
        )
        g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33, a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33 = _row_bwd_4x4(
            g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33,
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33,
            r1_0, r1_1, r1_2, r1_3,
        )
        g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33, a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33 = _col_bwd_4x4(
            g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33,
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33,
            c0_0, c0_1, c0_2, c0_3,
        )
        if rev < 4:
            g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33, a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33 = _row_bwd_4x4(
                g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33,
                a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33,
                r0_0, r0_1, r0_2, r0_3,
            )

    d0 = g00 * s00 + g01 * s01 + g02 * s02 + g03 * s03
    d1 = g10 * s10 + g11 * s11 + g12 * s12 + g13 * s13
    d2 = g20 * s20 + g21 * s21 + g22 * s22 + g23 * s23
    d3 = g30 * s30 + g31 * s31 + g32 * s32 + g33 * s33
    return (
        (g00 - d0) * s00, (g01 - d0) * s01, (g02 - d0) * s02, (g03 - d0) * s03,
        (g10 - d1) * s10, (g11 - d1) * s11, (g12 - d1) * s12, (g13 - d1) * s13,
        (g20 - d2) * s20, (g21 - d2) * s21, (g22 - d2) * s22, (g23 - d2) * s23,
        (g30 - d3) * s30, (g31 - d3) * s31, (g32 - d3) * s32, (g33 - d3) * s33,
    )


@triton.jit
def _sinkhorn_fwd_m4_kernel(
    x_ptr, out_ptr, T, eps,
    REPEAT: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    m = offs < T
    b = offs * 16
    x00 = tl.load(x_ptr + b + 0, mask=m, other=0.0)
    x01 = tl.load(x_ptr + b + 1, mask=m, other=0.0)
    x02 = tl.load(x_ptr + b + 2, mask=m, other=0.0)
    x03 = tl.load(x_ptr + b + 3, mask=m, other=0.0)
    x10 = tl.load(x_ptr + b + 4, mask=m, other=0.0)
    x11 = tl.load(x_ptr + b + 5, mask=m, other=0.0)
    x12 = tl.load(x_ptr + b + 6, mask=m, other=0.0)
    x13 = tl.load(x_ptr + b + 7, mask=m, other=0.0)
    x20 = tl.load(x_ptr + b + 8, mask=m, other=0.0)
    x21 = tl.load(x_ptr + b + 9, mask=m, other=0.0)
    x22 = tl.load(x_ptr + b + 10, mask=m, other=0.0)
    x23 = tl.load(x_ptr + b + 11, mask=m, other=0.0)
    x30 = tl.load(x_ptr + b + 12, mask=m, other=0.0)
    x31 = tl.load(x_ptr + b + 13, mask=m, other=0.0)
    x32 = tl.load(x_ptr + b + 14, mask=m, other=0.0)
    x33 = tl.load(x_ptr + b + 15, mask=m, other=0.0)

    a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33 = _sinkhorn_fwd_4x4_inline(
        x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33,
        eps, REPEAT=REPEAT,
    )

    tl.store(out_ptr + b + 0, a00, mask=m); tl.store(out_ptr + b + 1, a01, mask=m)
    tl.store(out_ptr + b + 2, a02, mask=m); tl.store(out_ptr + b + 3, a03, mask=m)
    tl.store(out_ptr + b + 4, a10, mask=m); tl.store(out_ptr + b + 5, a11, mask=m)
    tl.store(out_ptr + b + 6, a12, mask=m); tl.store(out_ptr + b + 7, a13, mask=m)
    tl.store(out_ptr + b + 8, a20, mask=m); tl.store(out_ptr + b + 9, a21, mask=m)
    tl.store(out_ptr + b + 10, a22, mask=m); tl.store(out_ptr + b + 11, a23, mask=m)
    tl.store(out_ptr + b + 12, a30, mask=m); tl.store(out_ptr + b + 13, a31, mask=m)
    tl.store(out_ptr + b + 14, a32, mask=m); tl.store(out_ptr + b + 15, a33, mask=m)


@triton.jit
def _sinkhorn_bwd_m4_20_kernel(
    go_ptr, x_ptr, gi_ptr, T, eps,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    m = offs < T
    b = offs * 16

    x00 = tl.load(x_ptr + b + 0, mask=m, other=0.0)
    x01 = tl.load(x_ptr + b + 1, mask=m, other=0.0)
    x02 = tl.load(x_ptr + b + 2, mask=m, other=0.0)
    x03 = tl.load(x_ptr + b + 3, mask=m, other=0.0)
    x10 = tl.load(x_ptr + b + 4, mask=m, other=0.0)
    x11 = tl.load(x_ptr + b + 5, mask=m, other=0.0)
    x12 = tl.load(x_ptr + b + 6, mask=m, other=0.0)
    x13 = tl.load(x_ptr + b + 7, mask=m, other=0.0)
    x20 = tl.load(x_ptr + b + 8, mask=m, other=0.0)
    x21 = tl.load(x_ptr + b + 9, mask=m, other=0.0)
    x22 = tl.load(x_ptr + b + 10, mask=m, other=0.0)
    x23 = tl.load(x_ptr + b + 11, mask=m, other=0.0)
    x30 = tl.load(x_ptr + b + 12, mask=m, other=0.0)
    x31 = tl.load(x_ptr + b + 13, mask=m, other=0.0)
    x32 = tl.load(x_ptr + b + 14, mask=m, other=0.0)
    x33 = tl.load(x_ptr + b + 15, mask=m, other=0.0)

    g00 = tl.load(go_ptr + b + 0, mask=m, other=0.0)
    g01 = tl.load(go_ptr + b + 1, mask=m, other=0.0)
    g02 = tl.load(go_ptr + b + 2, mask=m, other=0.0)
    g03 = tl.load(go_ptr + b + 3, mask=m, other=0.0)
    g10 = tl.load(go_ptr + b + 4, mask=m, other=0.0)
    g11 = tl.load(go_ptr + b + 5, mask=m, other=0.0)
    g12 = tl.load(go_ptr + b + 6, mask=m, other=0.0)
    g13 = tl.load(go_ptr + b + 7, mask=m, other=0.0)
    g20 = tl.load(go_ptr + b + 8, mask=m, other=0.0)
    g21 = tl.load(go_ptr + b + 9, mask=m, other=0.0)
    g22 = tl.load(go_ptr + b + 10, mask=m, other=0.0)
    g23 = tl.load(go_ptr + b + 11, mask=m, other=0.0)
    g30 = tl.load(go_ptr + b + 12, mask=m, other=0.0)
    g31 = tl.load(go_ptr + b + 13, mask=m, other=0.0)
    g32 = tl.load(go_ptr + b + 14, mask=m, other=0.0)
    g33 = tl.load(go_ptr + b + 15, mask=m, other=0.0)

    g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33 = _sinkhorn_bwd_4x4_20_inline(
        x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33,
        g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33,
        eps, BLOCK_T=BLOCK_T,
    )

    tl.store(gi_ptr + b + 0, g00, mask=m); tl.store(gi_ptr + b + 1, g01, mask=m)
    tl.store(gi_ptr + b + 2, g02, mask=m); tl.store(gi_ptr + b + 3, g03, mask=m)
    tl.store(gi_ptr + b + 4, g10, mask=m); tl.store(gi_ptr + b + 5, g11, mask=m)
    tl.store(gi_ptr + b + 6, g12, mask=m); tl.store(gi_ptr + b + 7, g13, mask=m)
    tl.store(gi_ptr + b + 8, g20, mask=m); tl.store(gi_ptr + b + 9, g21, mask=m)
    tl.store(gi_ptr + b + 10, g22, mask=m); tl.store(gi_ptr + b + 11, g23, mask=m)
    tl.store(gi_ptr + b + 12, g30, mask=m); tl.store(gi_ptr + b + 13, g31, mask=m)
    tl.store(gi_ptr + b + 14, g32, mask=m); tl.store(gi_ptr + b + 15, g33, mask=m)


def sinkhorn_fwd(
    comb_pre: torch.Tensor,
    repeat: int = 20,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Register-resident Sinkhorn forward for ``[T, M, M]`` fp32 logits."""
    assert comb_pre.ndim == 3 and comb_pre.shape[1] == comb_pre.shape[2], f"bad comb_pre shape {tuple(comb_pre.shape)}"
    T, M, _ = comb_pre.shape
    x = comb_pre.contiguous()
    if x.dtype != torch.float32:
        x = x.float()
    if out is None:
        out = torch.empty_like(x)
    if M == 4 and repeat >= 1:
        block_t = 64
        _sinkhorn_fwd_m4_kernel[(triton.cdiv(T, block_t),)](
            x, out, T, float(eps), REPEAT=repeat, BLOCK_T=block_t, num_warps=2,
        )
        return out
    from tile_kernels.mhc.sinkhorn_kernel import mhc_sinkhorn_fwd
    mhc_sinkhorn_fwd(x, out, repeat, eps)
    return out


def sinkhorn_bwd(
    grad_comb: torch.Tensor,
    comb_pre: torch.Tensor,
    repeat: int = 20,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Register-resident Sinkhorn backward for ``[T, M, M]`` fp32."""
    assert comb_pre.ndim == 3 and comb_pre.shape[1] == comb_pre.shape[2], f"bad comb_pre shape {tuple(comb_pre.shape)}"
    T, M, _ = comb_pre.shape
    go = grad_comb.contiguous()
    x = comb_pre.contiguous()
    if go.dtype != torch.float32:
        go = go.float()
    if x.dtype != torch.float32:
        x = x.float()
    if out is None:
        out = torch.empty_like(x)
    if M == 4 and repeat == 20:
        block_t = 64
        _sinkhorn_bwd_m4_20_kernel[(triton.cdiv(T, block_t),)](
            go, x, out, T, float(eps), BLOCK_T=block_t, num_warps=2,
        )
        return out
    from tile_kernels.mhc.sinkhorn_kernel import mhc_sinkhorn_bwd
    mhc_sinkhorn_bwd(go, x, out, repeat, eps)
    return out


# ---------------------------------------------------------------------------
# 2. Fused Forward: prenorm+apply_mix + fused rmsnorm+split+sinkhorn
# ---------------------------------------------------------------------------


@triton.jit
def _hcpre_prenorm_apply_fwd_kernel(
    x_ptr,
    pm_ptr,
    fn_ptr,
    y_ptr,
    om_ptr,
    ss_ptr,
    T,
    M: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    t64 = offs_t[:, None].to(tl.int64)
    offs_n = tl.arange(0, N_PAD)
    n_mask = offs_n < N
    K: tl.constexpr = M * D

    om_acc = tl.zeros([BLOCK_T, N_PAD], dtype=tl.float32)
    ss_acc = tl.zeros([BLOCK_T], dtype=tl.float32)

    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        td_mask = t_mask[:, None] & d_mask[None, :]
        y_acc = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
        for m_idx in range(M):
            pm = tl.load(pm_ptr + offs_t * M + m_idx, mask=t_mask, other=0.0).to(tl.float32)
            xm = tl.load(
                x_ptr + t64 * K + m_idx * D + offs_d[None, :],
                mask=td_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            y_acc += pm[:, None] * xm
            ss_acc += tl.sum(xm * xm, axis=1)
            fn_tile = tl.load(
                fn_ptr + offs_n[:, None] * K + m_idx * D + offs_d[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            om_acc += tl.dot(xm, tl.trans(fn_tile), input_precision="tf32")
        tl.store(
            y_ptr + t64 * D + offs_d[None, :],
            y_acc.to(y_ptr.dtype.element_ty),
            mask=td_mask,
            eviction_policy="evict_first",
        )

    tl.store(
        om_ptr + t64 * N + offs_n[None, :],
        om_acc,
        mask=t_mask[:, None] & n_mask[None, :],
    )
    tl.store(ss_ptr + offs_t, ss_acc, mask=t_mask)


@triton.jit
def _hcpre_rmsnorm_split_sinkhorn_fwd_m4_kernel(
    om_ptr,
    ss_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    T,
    K,
    hc_eps,
    norm_eps,
    REPEAT: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    m = offs < T

    ss = tl.load(ss_ptr + offs, mask=m, other=0.0)
    rsqrt = tl.math.rsqrt(ss * (1.0 / K) + norm_eps)

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    b24 = offs * 24
    b4 = offs * 4
    b16 = offs * 16

    for j in tl.static_range(4):
        om = tl.load(om_ptr + b24 + j, mask=m, other=0.0)
        bj = tl.load(base_ptr + j)
        val = tl.sigmoid(om * rsqrt * s0 + bj) + hc_eps
        tl.store(pre_ptr + b4 + j, val, mask=m)

    for j in tl.static_range(4):
        om = tl.load(om_ptr + b24 + 4 + j, mask=m, other=0.0)
        bj = tl.load(base_ptr + 4 + j)
        val = 2.0 * tl.sigmoid(om * rsqrt * s1 + bj)
        tl.store(post_ptr + b4 + j, val, mask=m)

    rs2 = rsqrt * s2
    x00 = tl.load(om_ptr + b24 + 8, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 8)
    x01 = tl.load(om_ptr + b24 + 9, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 9)
    x02 = tl.load(om_ptr + b24 + 10, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 10)
    x03 = tl.load(om_ptr + b24 + 11, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 11)
    x10 = tl.load(om_ptr + b24 + 12, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 12)
    x11 = tl.load(om_ptr + b24 + 13, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 13)
    x12 = tl.load(om_ptr + b24 + 14, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 14)
    x13 = tl.load(om_ptr + b24 + 15, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 15)
    x20 = tl.load(om_ptr + b24 + 16, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 16)
    x21 = tl.load(om_ptr + b24 + 17, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 17)
    x22 = tl.load(om_ptr + b24 + 18, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 18)
    x23 = tl.load(om_ptr + b24 + 19, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 19)
    x30 = tl.load(om_ptr + b24 + 20, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 20)
    x31 = tl.load(om_ptr + b24 + 21, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 21)
    x32 = tl.load(om_ptr + b24 + 22, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 22)
    x33 = tl.load(om_ptr + b24 + 23, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 23)

    a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33 = _sinkhorn_fwd_4x4_inline(
        x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33,
        hc_eps, REPEAT=REPEAT,
    )

    tl.store(comb_ptr + b16 + 0, a00, mask=m); tl.store(comb_ptr + b16 + 1, a01, mask=m)
    tl.store(comb_ptr + b16 + 2, a02, mask=m); tl.store(comb_ptr + b16 + 3, a03, mask=m)
    tl.store(comb_ptr + b16 + 4, a10, mask=m); tl.store(comb_ptr + b16 + 5, a11, mask=m)
    tl.store(comb_ptr + b16 + 6, a12, mask=m); tl.store(comb_ptr + b16 + 7, a13, mask=m)
    tl.store(comb_ptr + b16 + 8, a20, mask=m); tl.store(comb_ptr + b16 + 9, a21, mask=m)
    tl.store(comb_ptr + b16 + 10, a22, mask=m); tl.store(comb_ptr + b16 + 11, a23, mask=m)
    tl.store(comb_ptr + b16 + 12, a30, mask=m); tl.store(comb_ptr + b16 + 13, a31, mask=m)
    tl.store(comb_ptr + b16 + 14, a32, mask=m); tl.store(comb_ptr + b16 + 15, a33, mask=m)


# ---------------------------------------------------------------------------
# 3. Fused small-chain backward: sinkhorn_bwd + split_mixes_bwd + rmsnorm_bwd
# ---------------------------------------------------------------------------


@triton.jit
def _hcpre_small_bwd_m4_20_kernel(
    om_ptr,
    ss_ptr,
    scale_ptr,
    base_ptr,
    gp_ptr,
    gpo_ptr,
    gc_ptr,
    dom_ptr,
    dss_ptr,
    ds_part_ptr,
    db_part_ptr,
    T,
    K,
    hc_eps,
    norm_eps,
    has_gp,
    has_gpo,
    has_gc,
    BLOCK_T: tl.constexpr,
):
    """Single-warp fused sinkhorn_bwd + split_mixes_bwd + rmsnorm_bwd (zero SMEM/sync).

    Runs Sinkhorn first to minimize live register footprint, then reloads L1-hot
    ``out_mul`` for dot products and warp-level partial sums of d_scale/d_base.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    m = offs < T
    zeros = tl.zeros([BLOCK_T], dtype=tl.float32)

    ss = tl.load(ss_ptr + offs, mask=m, other=0.0)
    rsqrt = tl.math.rsqrt(ss * (1.0 / K) + norm_eps)
    s2 = tl.load(scale_ptr + 2)
    b24 = offs * 24
    b4 = offs * 4
    b16 = offs * 16

    dc00 = zeros; dc01 = zeros; dc02 = zeros; dc03 = zeros
    dc10 = zeros; dc11 = zeros; dc12 = zeros; dc13 = zeros
    dc20 = zeros; dc21 = zeros; dc22 = zeros; dc23 = zeros
    dc30 = zeros; dc31 = zeros; dc32 = zeros; dc33 = zeros

    if has_gc != 0:
        rs2 = rsqrt * s2
        x00 = tl.load(om_ptr + b24 + 8, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 8)
        x01 = tl.load(om_ptr + b24 + 9, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 9)
        x02 = tl.load(om_ptr + b24 + 10, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 10)
        x03 = tl.load(om_ptr + b24 + 11, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 11)
        x10 = tl.load(om_ptr + b24 + 12, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 12)
        x11 = tl.load(om_ptr + b24 + 13, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 13)
        x12 = tl.load(om_ptr + b24 + 14, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 14)
        x13 = tl.load(om_ptr + b24 + 15, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 15)
        x20 = tl.load(om_ptr + b24 + 16, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 16)
        x21 = tl.load(om_ptr + b24 + 17, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 17)
        x22 = tl.load(om_ptr + b24 + 18, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 18)
        x23 = tl.load(om_ptr + b24 + 19, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 19)
        x30 = tl.load(om_ptr + b24 + 20, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 20)
        x31 = tl.load(om_ptr + b24 + 21, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 21)
        x32 = tl.load(om_ptr + b24 + 22, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 22)
        x33 = tl.load(om_ptr + b24 + 23, mask=m, other=0.0) * rs2 + tl.load(base_ptr + 23)

        g00 = tl.load(gc_ptr + b16 + 0, mask=m, other=0.0).to(tl.float32)
        g01 = tl.load(gc_ptr + b16 + 1, mask=m, other=0.0).to(tl.float32)
        g02 = tl.load(gc_ptr + b16 + 2, mask=m, other=0.0).to(tl.float32)
        g03 = tl.load(gc_ptr + b16 + 3, mask=m, other=0.0).to(tl.float32)
        g10 = tl.load(gc_ptr + b16 + 4, mask=m, other=0.0).to(tl.float32)
        g11 = tl.load(gc_ptr + b16 + 5, mask=m, other=0.0).to(tl.float32)
        g12 = tl.load(gc_ptr + b16 + 6, mask=m, other=0.0).to(tl.float32)
        g13 = tl.load(gc_ptr + b16 + 7, mask=m, other=0.0).to(tl.float32)
        g20 = tl.load(gc_ptr + b16 + 8, mask=m, other=0.0).to(tl.float32)
        g21 = tl.load(gc_ptr + b16 + 9, mask=m, other=0.0).to(tl.float32)
        g22 = tl.load(gc_ptr + b16 + 10, mask=m, other=0.0).to(tl.float32)
        g23 = tl.load(gc_ptr + b16 + 11, mask=m, other=0.0).to(tl.float32)
        g30 = tl.load(gc_ptr + b16 + 12, mask=m, other=0.0).to(tl.float32)
        g31 = tl.load(gc_ptr + b16 + 13, mask=m, other=0.0).to(tl.float32)
        g32 = tl.load(gc_ptr + b16 + 14, mask=m, other=0.0).to(tl.float32)
        g33 = tl.load(gc_ptr + b16 + 15, mask=m, other=0.0).to(tl.float32)

        dc00, dc01, dc02, dc03, dc10, dc11, dc12, dc13, dc20, dc21, dc22, dc23, dc30, dc31, dc32, dc33 = _sinkhorn_bwd_4x4_20_inline(
            x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33,
            g00, g01, g02, g03, g10, g11, g12, g13, g20, g21, g22, g23, g30, g31, g32, g33,
            hc_eps, BLOCK_T=BLOCK_T,
        )
        dc00 = tl.where(m, dc00, 0.0); dc01 = tl.where(m, dc01, 0.0); dc02 = tl.where(m, dc02, 0.0); dc03 = tl.where(m, dc03, 0.0)
        dc10 = tl.where(m, dc10, 0.0); dc11 = tl.where(m, dc11, 0.0); dc12 = tl.where(m, dc12, 0.0); dc13 = tl.where(m, dc13, 0.0)
        dc20 = tl.where(m, dc20, 0.0); dc21 = tl.where(m, dc21, 0.0); dc22 = tl.where(m, dc22, 0.0); dc23 = tl.where(m, dc23, 0.0)
        dc30 = tl.where(m, dc30, 0.0); dc31 = tl.where(m, dc31, 0.0); dc32 = tl.where(m, dc32, 0.0); dc33 = tl.where(m, dc33, 0.0)

    comb_dot = (
        dc00 * tl.load(om_ptr + b24 + 8, mask=m, other=0.0) + dc01 * tl.load(om_ptr + b24 + 9, mask=m, other=0.0)
        + dc02 * tl.load(om_ptr + b24 + 10, mask=m, other=0.0) + dc03 * tl.load(om_ptr + b24 + 11, mask=m, other=0.0)
        + dc10 * tl.load(om_ptr + b24 + 12, mask=m, other=0.0) + dc11 * tl.load(om_ptr + b24 + 13, mask=m, other=0.0)
        + dc12 * tl.load(om_ptr + b24 + 14, mask=m, other=0.0) + dc13 * tl.load(om_ptr + b24 + 15, mask=m, other=0.0)
        + dc20 * tl.load(om_ptr + b24 + 16, mask=m, other=0.0) + dc21 * tl.load(om_ptr + b24 + 17, mask=m, other=0.0)
        + dc22 * tl.load(om_ptr + b24 + 18, mask=m, other=0.0) + dc23 * tl.load(om_ptr + b24 + 19, mask=m, other=0.0)
        + dc30 * tl.load(om_ptr + b24 + 20, mask=m, other=0.0) + dc31 * tl.load(om_ptr + b24 + 21, mask=m, other=0.0)
        + dc32 * tl.load(om_ptr + b24 + 22, mask=m, other=0.0) + dc33 * tl.load(om_ptr + b24 + 23, mask=m, other=0.0)
    )
    dot_acc = comb_dot * s2
    tl.store(ds_part_ptr + pid * 3 + 2, tl.sum(comb_dot * rsqrt, axis=0))

    rs2 = rsqrt * s2
    tl.store(dom_ptr + b24 + 8, dc00 * rs2, mask=m); tl.store(dom_ptr + b24 + 9, dc01 * rs2, mask=m)
    tl.store(dom_ptr + b24 + 10, dc02 * rs2, mask=m); tl.store(dom_ptr + b24 + 11, dc03 * rs2, mask=m)
    tl.store(dom_ptr + b24 + 12, dc10 * rs2, mask=m); tl.store(dom_ptr + b24 + 13, dc11 * rs2, mask=m)
    tl.store(dom_ptr + b24 + 14, dc12 * rs2, mask=m); tl.store(dom_ptr + b24 + 15, dc13 * rs2, mask=m)
    tl.store(dom_ptr + b24 + 16, dc20 * rs2, mask=m); tl.store(dom_ptr + b24 + 17, dc21 * rs2, mask=m)
    tl.store(dom_ptr + b24 + 18, dc22 * rs2, mask=m); tl.store(dom_ptr + b24 + 19, dc23 * rs2, mask=m)
    tl.store(dom_ptr + b24 + 20, dc30 * rs2, mask=m); tl.store(dom_ptr + b24 + 21, dc31 * rs2, mask=m)
    tl.store(dom_ptr + b24 + 22, dc32 * rs2, mask=m); tl.store(dom_ptr + b24 + 23, dc33 * rs2, mask=m)

    tl.store(db_part_ptr + pid * 24 + 8, tl.sum(dc00, axis=0)); tl.store(db_part_ptr + pid * 24 + 9, tl.sum(dc01, axis=0))
    tl.store(db_part_ptr + pid * 24 + 10, tl.sum(dc02, axis=0)); tl.store(db_part_ptr + pid * 24 + 11, tl.sum(dc03, axis=0))
    tl.store(db_part_ptr + pid * 24 + 12, tl.sum(dc10, axis=0)); tl.store(db_part_ptr + pid * 24 + 13, tl.sum(dc11, axis=0))
    tl.store(db_part_ptr + pid * 24 + 14, tl.sum(dc12, axis=0)); tl.store(db_part_ptr + pid * 24 + 15, tl.sum(dc13, axis=0))
    tl.store(db_part_ptr + pid * 24 + 16, tl.sum(dc20, axis=0)); tl.store(db_part_ptr + pid * 24 + 17, tl.sum(dc21, axis=0))
    tl.store(db_part_ptr + pid * 24 + 18, tl.sum(dc22, axis=0)); tl.store(db_part_ptr + pid * 24 + 19, tl.sum(dc23, axis=0))
    tl.store(db_part_ptr + pid * 24 + 20, tl.sum(dc30, axis=0)); tl.store(db_part_ptr + pid * 24 + 21, tl.sum(dc31, axis=0))
    tl.store(db_part_ptr + pid * 24 + 22, tl.sum(dc32, axis=0)); tl.store(db_part_ptr + pid * 24 + 23, tl.sum(dc33, axis=0))

    s0 = tl.load(scale_ptr + 0)
    ds0_acc = zeros
    for j in tl.static_range(4):
        omv = tl.load(om_ptr + b24 + j, mask=m, other=0.0)
        mix = omv * rsqrt
        dl = zeros
        if has_gp != 0:
            gpv = tl.load(gp_ptr + b4 + j, mask=m, other=0.0).to(tl.float32)
            sig = tl.sigmoid(mix * s0 + tl.load(base_ptr + j))
            dl = tl.where(m, gpv * sig * (1.0 - sig), 0.0)
        dm = dl * s0
        dot_acc += dm * omv
        ds0_acc += dl * mix
        tl.store(db_part_ptr + pid * 24 + j, tl.sum(dl, axis=0))
        tl.store(dom_ptr + b24 + j, dm * rsqrt, mask=m)
    tl.store(ds_part_ptr + pid * 3 + 0, tl.sum(ds0_acc, axis=0))

    s1 = tl.load(scale_ptr + 1)
    ds1_acc = zeros
    for j in tl.static_range(4):
        omv = tl.load(om_ptr + b24 + 4 + j, mask=m, other=0.0)
        mix = omv * rsqrt
        dl = zeros
        if has_gpo != 0:
            gpov = tl.load(gpo_ptr + b4 + j, mask=m, other=0.0).to(tl.float32)
            sig = tl.sigmoid(mix * s1 + tl.load(base_ptr + 4 + j))
            dl = tl.where(m, gpov * (2.0 * sig * (1.0 - sig)), 0.0)
        dm = dl * s1
        dot_acc += dm * omv
        ds1_acc += dl * mix
        tl.store(db_part_ptr + pid * 24 + 4 + j, tl.sum(dl, axis=0))
        tl.store(dom_ptr + b24 + 4 + j, dm * rsqrt, mask=m)
    tl.store(ds_part_ptr + pid * 3 + 1, tl.sum(ds1_acc, axis=0))

    dss = -0.5 * dot_acc * rsqrt * _rcp_fast(ss + norm_eps * K)
    tl.store(dss_ptr + offs, dss, mask=m)


# ---------------------------------------------------------------------------
# 4. Fused hcpre_dx_apply_bwd, hcpre_dfn_bwd, and mega-fused hcpre_dx_dfn_apply_bwd
# ---------------------------------------------------------------------------


@triton.jit
def _hcpre_dx_apply_bwd_m4_kernel(
    x_ptr,
    gy_ptr,
    dom_ptr,
    fn_ptr,
    dss_ptr,
    pm_ptr,
    xg_ptr,
    gpm_ptr,
    T,
    D: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_GY: tl.constexpr,
):
    """M=4 d0-outer fused kernel: reads x once, grad_y once, writes x_grad + grad_pre_mix."""
    pid_t = tl.program_id(0)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    t64 = offs_t[:, None].to(tl.int64)
    offs_n = tl.arange(0, N_PAD)
    n_mask = offs_n < N
    K: tl.constexpr = 4 * D

    dom = tl.load(
        dom_ptr + t64 * N + offs_n[None, :],
        mask=t_mask[:, None] & n_mask[None, :],
        other=0.0,
    )
    dss2 = 2.0 * tl.load(dss_ptr + offs_t, mask=t_mask, other=0.0)
    pm0 = tl.load(pm_ptr + offs_t * 4 + 0, mask=t_mask, other=0.0).to(tl.float32)
    pm1 = tl.load(pm_ptr + offs_t * 4 + 1, mask=t_mask, other=0.0).to(tl.float32)
    pm2 = tl.load(pm_ptr + offs_t * 4 + 2, mask=t_mask, other=0.0).to(tl.float32)
    pm3 = tl.load(pm_ptr + offs_t * 4 + 3, mask=t_mask, other=0.0).to(tl.float32)
    g0 = tl.zeros([BLOCK_T], dtype=tl.float32)
    g1 = tl.zeros([BLOCK_T], dtype=tl.float32)
    g2 = tl.zeros([BLOCK_T], dtype=tl.float32)
    g3 = tl.zeros([BLOCK_T], dtype=tl.float32)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        td_mask = t_mask[:, None] & d_mask[None, :]
        if HAS_GY:
            gy_t = tl.load(gy_ptr + t64 * D + offs_d[None, :], mask=td_mask, other=0.0).to(tl.float32)
        for m_idx in tl.static_range(4):
            pm_m = pm0 if m_idx == 0 else (pm1 if m_idx == 1 else (pm2 if m_idx == 2 else pm3))
            xt = tl.load(
                x_ptr + t64 * K + m_idx * D + offs_d[None, :],
                mask=td_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            ft = tl.load(
                fn_ptr + offs_n[:, None] * K + m_idx * D + offs_d[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            dx = tl.dot(dom, ft, input_precision="tf32") + dss2[:, None] * xt
            if HAS_GY:
                dx += pm_m[:, None] * gy_t
            tl.store(
                xg_ptr + t64 * K + m_idx * D + offs_d[None, :],
                dx.to(xg_ptr.dtype.element_ty),
                mask=td_mask,
                eviction_policy="evict_first",
            )
            if HAS_GY:
                s = tl.sum(gy_t * xt, axis=1)
                if m_idx == 0:
                    g0 += s
                elif m_idx == 1:
                    g1 += s
                elif m_idx == 2:
                    g2 += s
                else:
                    g3 += s

    tl.store(gpm_ptr + offs_t * 4 + 0, g0, mask=t_mask)
    tl.store(gpm_ptr + offs_t * 4 + 1, g1, mask=t_mask)
    tl.store(gpm_ptr + offs_t * 4 + 2, g2, mask=t_mask)
    tl.store(gpm_ptr + offs_t * 4 + 3, g3, mask=t_mask)


@triton.jit
def _hcpre_dx_apply_bwd_gen_kernel(
    x_ptr,
    gy_ptr,
    dom_ptr,
    fn_ptr,
    dss_ptr,
    pm_ptr,
    xg_ptr,
    gpm_ptr,
    T,
    M: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_GY: tl.constexpr,
):
    pid_t = tl.program_id(0)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    t64 = offs_t[:, None].to(tl.int64)
    offs_n = tl.arange(0, N_PAD)
    n_mask = offs_n < N
    K: tl.constexpr = M * D

    dom = tl.load(dom_ptr + t64 * N + offs_n[None, :], mask=t_mask[:, None] & n_mask[None, :], other=0.0)
    dss2 = 2.0 * tl.load(dss_ptr + offs_t, mask=t_mask, other=0.0)

    for m_idx in range(M):
        pm_m = tl.load(pm_ptr + offs_t * M + m_idx, mask=t_mask, other=0.0).to(tl.float32)
        gpm_acc = tl.zeros([BLOCK_T], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D)
            d_mask = offs_d < D
            td_mask = t_mask[:, None] & d_mask[None, :]
            xt = tl.load(x_ptr + t64 * K + m_idx * D + offs_d[None, :], mask=td_mask, other=0.0).to(tl.float32)
            ft = tl.load(fn_ptr + offs_n[:, None] * K + m_idx * D + offs_d[None, :], mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            dx = tl.dot(dom, ft, input_precision="tf32") + dss2[:, None] * xt
            if HAS_GY:
                gyt = tl.load(gy_ptr + t64 * D + offs_d[None, :], mask=td_mask, other=0.0).to(tl.float32)
                dx += pm_m[:, None] * gyt
                gpm_acc += tl.sum(gyt * xt, axis=1)
            tl.store(xg_ptr + t64 * K + m_idx * D + offs_d[None, :], dx.to(xg_ptr.dtype.element_ty), mask=td_mask)
        tl.store(gpm_ptr + offs_t * M + m_idx, gpm_acc, mask=t_mask)


@triton.jit
def _hcpre_dfn_bwd_split_kernel(
    dom_ptr,
    x_ptr,
    part_ptr,
    T,
    K: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    SPLIT_T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = tl.arange(0, N_PAD)
    n_mask = offs_n < N
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K

    num_t_blks = tl.cdiv(T, BLOCK_T)
    b_start = (pid_s * num_t_blks) // SPLIT_T
    b_end = ((pid_s + 1) * num_t_blks) // SPLIT_T

    acc = tl.zeros([N_PAD, BLOCK_K], dtype=tl.float32)
    for b_idx in range(b_start, b_end):
        offs_t = b_idx * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = offs_t < T
        t64 = offs_t[:, None].to(tl.int64)
        dom = tl.load(
            dom_ptr + t64 * N + offs_n[None, :],
            mask=t_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        x_tile = tl.load(
            x_ptr + t64 * K + offs_k[None, :],
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc += tl.dot(tl.trans(dom), x_tile, input_precision="tf32")

    tl.store(
        part_ptr + pid_s * (N * K) + offs_n[:, None] * K + offs_k[None, :],
        acc,
        mask=n_mask[:, None] & k_mask[None, :],
    )


@triton.jit
def _reduce_dfn_split_kernel(
    part_ptr,
    out_ptr,
    K: tl.constexpr,
    N: tl.constexpr,
    SPLIT_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for s in range(SPLIT_T):
        acc += tl.load(
            part_ptr + s * (N * K) + pid_n * K + offs_k,
            mask=k_mask,
            other=0.0,
        )
    tl.store(out_ptr + pid_n * K + offs_k, acc, mask=k_mask)


@triton.jit
def _hcpre_dx_dfn_apply_bwd_kernel(
    x_ptr,
    gy_ptr,
    dom_ptr,
    fn_ptr,
    dss_ptr,
    pm_ptr,
    xg_ptr,
    gpm_out_ptr,
    dfn_part_ptr,
    T,
    M: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    SPLIT_T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_D: tl.constexpr,
    HAS_GY: tl.constexpr,
):
    """Single-pass mega-fused backward computing x_grad, grad_pre_mix, and d_fn partials.

    For D <= 256 (NUM_D == 1), grad_pre_mix is written directly without any partial
    buffer, and grid (SPLIT_T=20, M=4, 1) = 80 CTAs executes in a single wave on 82 SMs
    with zero register spills.
    """
    pid_s = tl.program_id(0)
    m_idx = tl.program_id(1)
    pid_d = tl.program_id(2)
    K: tl.constexpr = M * D

    offs_n = tl.arange(0, N_PAD)
    n_mask = offs_n < N
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    fn_t = tl.load(
        fn_ptr + offs_n[:, None] * K + m_idx * D + offs_d[None, :],
        mask=n_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    dfn_acc = tl.zeros([N_PAD, BLOCK_D], dtype=tl.float32)

    num_t_blks = tl.cdiv(T, BLOCK_T)
    b_start = (pid_s * num_t_blks) // SPLIT_T
    b_end = ((pid_s + 1) * num_t_blks) // SPLIT_T
    gpm_base = (pid_d * M + m_idx) * T

    for b_idx in range(b_start, b_end):
        offs_t = b_idx * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = offs_t < T
        t64 = offs_t[:, None].to(tl.int64)
        td_mask = t_mask[:, None] & d_mask[None, :]

        dom = tl.load(
            dom_ptr + t64 * N + offs_n[None, :],
            mask=t_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        dss2 = 2.0 * tl.load(dss_ptr + offs_t, mask=t_mask, other=0.0)
        xt = tl.load(
            x_ptr + t64 * K + m_idx * D + offs_d[None, :],
            mask=td_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        if HAS_GY:
            pm_m = tl.load(pm_ptr + offs_t * M + m_idx, mask=t_mask, other=0.0).to(tl.float32)
            gyt = tl.load(
                gy_ptr + t64 * D + offs_d[None, :],
                mask=td_mask,
                other=0.0,
            ).to(tl.float32)
            dx = tl.dot(dom, fn_t, input_precision="tf32") + dss2[:, None] * xt + pm_m[:, None] * gyt
        else:
            dx = tl.dot(dom, fn_t, input_precision="tf32") + dss2[:, None] * xt

        tl.store(
            xg_ptr + t64 * K + m_idx * D + offs_d[None, :],
            dx.to(xg_ptr.dtype.element_ty),
            mask=td_mask,
            eviction_policy="evict_first",
        )
        dfn_acc += tl.dot(tl.trans(dom), xt, input_precision="tf32")

        if HAS_GY:
            gp_v = tl.sum(gyt * xt, axis=1)
            if NUM_D == 1:
                tl.store(gpm_out_ptr + offs_t * M + m_idx, gp_v, mask=t_mask)
            else:
                tl.store(gpm_out_ptr + gpm_base + offs_t, gp_v, mask=t_mask)
        else:
            if NUM_D == 1:
                tl.store(gpm_out_ptr + offs_t * M + m_idx, tl.zeros([BLOCK_T], dtype=tl.float32), mask=t_mask)

    tl.store(
        dfn_part_ptr + pid_s * (N * K) + offs_n[:, None] * K + m_idx * D + offs_d[None, :],
        dfn_acc,
        mask=n_mask[:, None] & d_mask[None, :],
    )


@triton.jit
def _fused_bwd_epilogue_reduce_kernel(
    dfn_part_ptr,
    dfn_out_ptr,
    gpm_part_ptr,
    gpm_out_ptr,
    ds_part_ptr,
    db_part_ptr,
    ds_out_ptr,
    db_out_ptr,
    T,
    G_SB,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    SPLIT_T: tl.constexpr,
    NUM_D: tl.constexpr,
    HAS_GY: tl.constexpr,
    HAS_SB: tl.constexpr,
    N_DFN_BLKS: tl.constexpr,
    N_GPM_BLKS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Unified deterministic epilogue reducing d_fn, optional grad_pre_mix, d_scale, d_base."""
    pid = tl.program_id(0)
    if pid < N_DFN_BLKS:
        blks_per_n: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
        n_idx = pid // blks_per_n
        k_blk = pid % blks_per_n
        offs_k = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        acc = tl.zeros([BLOCK_K], dtype=tl.float32)
        for s in range(SPLIT_T):
            acc += tl.load(dfn_part_ptr + s * (N * K) + n_idx * K + offs_k, mask=k_mask, other=0.0)
        tl.store(dfn_out_ptr + n_idx * K + offs_k, acc, mask=k_mask)
    elif pid < N_DFN_BLKS + N_GPM_BLKS:
        t_pid = pid - N_DFN_BLKS
        offs_t = t_pid * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = offs_t < T
        for m_idx in range(M):
            acc = tl.zeros([BLOCK_T], dtype=tl.float32)
            if HAS_GY:
                for d_idx in range(NUM_D):
                    acc += tl.load(gpm_part_ptr + (d_idx * M + m_idx) * T + offs_t, mask=t_mask, other=0.0)
            tl.store(gpm_out_ptr + offs_t * M + m_idx, acc, mask=t_mask)
    else:
        if HAS_SB:
            sb_id = pid - (N_DFN_BLKS + N_GPM_BLKS)
            acc_s = 0.0
            for g0 in range(0, G_SB, BLOCK_G):
                offs = g0 + tl.arange(0, BLOCK_G)
                mask = offs < G_SB
                if sb_id < N:
                    v = tl.load(db_part_ptr + offs * N + sb_id, mask=mask, other=0.0)
                else:
                    v = tl.load(ds_part_ptr + offs * 3 + (sb_id - N), mask=mask, other=0.0)
                acc_s += tl.sum(v, axis=0)
            if sb_id < N:
                tl.store(db_out_ptr + sb_id, acc_s)
            else:
                tl.store(ds_out_ptr + (sb_id - N), acc_s)


def hcpre_dx_apply_bwd(
    x: torch.Tensor,
    grad_y: torch.Tensor | None,
    d_out_mul: torch.Tensor,
    hc_fn: torch.Tensor,
    d_sqrsum: torch.Tensor,
    pre_mix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused backward computing ``x_grad`` [T,M,D] and ``grad_pre_mix`` [T,M]."""
    assert x.ndim == 3, f"bad x shape {tuple(x.shape)}"
    T, M, D = x.shape
    K = M * D
    N = hc_fn.shape[0]
    assert hc_fn.shape == (N, K), f"bad hc_fn shape {tuple(hc_fn.shape)}"
    x_c = x.contiguous()
    dom_c = d_out_mul.contiguous().view(T, N).float()
    fn_c = hc_fn.contiguous().float()
    dss_c = d_sqrsum.contiguous().view(T).float()
    pm_c = pre_mix.contiguous().view(T, M).float()
    has_gy = grad_y is not None
    gy_c = grad_y.contiguous().view(T, D) if has_gy else x_c

    x_grad = torch.empty_like(x_c)
    grad_pre_mix = torch.empty((T, M), dtype=torch.float32, device=x.device)

    n_pad = max(16, _pow2_ge(N))
    block_t = 32
    block_d = max(16, min(128, _pow2_ge(D)))
    if M == 4:
        _hcpre_dx_apply_bwd_m4_kernel[(triton.cdiv(T, block_t),)](
            x_c, gy_c, dom_c, fn_c, dss_c, pm_c, x_grad, grad_pre_mix,
            T, D=D, N=N, N_PAD=n_pad, BLOCK_T=block_t, BLOCK_D=block_d,
            HAS_GY=has_gy, num_warps=4, num_stages=2,
        )
    else:
        _hcpre_dx_apply_bwd_gen_kernel[(triton.cdiv(T, block_t),)](
            x_c, gy_c, dom_c, fn_c, dss_c, pm_c, x_grad, grad_pre_mix,
            T, M=M, D=D, N=N, N_PAD=n_pad, BLOCK_T=block_t, BLOCK_D=block_d,
            HAS_GY=has_gy, num_warps=4, num_stages=2,
        )
    return x_grad, grad_pre_mix


def hcpre_dfn_bwd(
    d_out_mul: torch.Tensor,
    x: torch.Tensor,
    split_t: int = 10,
) -> torch.Tensor:
    """Compute ``d_fn = d_out_mul.T @ x`` [N,K] fp32 directly from bf16 ``x``."""
    T = x.shape[0]
    K = x.numel() // T
    N = d_out_mul.numel() // T
    dom_c = d_out_mul.contiguous().view(T, N).float()
    x_c = x.contiguous().view(T, K)

    n_pad = max(16, _pow2_ge(N))
    block_t = 64
    block_k = max(16, min(128, _pow2_ge(K)))
    eff_splits = max(1, min(split_t, triton.cdiv(T, block_t)))
    part = torch.empty((eff_splits, N, K), dtype=torch.float32, device=x.device)
    _hcpre_dfn_bwd_split_kernel[(eff_splits, triton.cdiv(K, block_k))](
        dom_c, x_c, part, T,
        K=K, N=N, N_PAD=n_pad, SPLIT_T=eff_splits, BLOCK_T=block_t, BLOCK_K=block_k,
        num_warps=4, num_stages=3,
    )
    if eff_splits == 1:
        return part.squeeze(0)
    out = torch.empty((N, K), dtype=torch.float32, device=x.device)
    red_bk = min(256, _pow2_ge(K))
    _reduce_dfn_split_kernel[(N, triton.cdiv(K, red_bk))](
        part, out, K=K, N=N, SPLIT_T=eff_splits, BLOCK_K=red_bk, num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 5. Autograd Function: HcPreTileDeepGEMMOpt
# ---------------------------------------------------------------------------


class HcPreTileDeepGEMMOpt(torch.autograd.Function):
    """SOL-fused HcPre forward & backward with identical API to HcPreTileDeepGEMM."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        hc_eps: float,
        norm_eps: float,
    ):
        assert x.ndim == 3 and x.shape[1] == hc_mult, f"bad HcPre x shape {tuple(x.shape)}"
        x = x.contiguous()
        pre_mix = pre_mix.contiguous().float()
        hc_fn_c = hc_fn.contiguous().float()
        hc_scale_c = hc_scale.contiguous().float()
        hc_base_c = hc_base.contiguous().float()
        T, M, D = x.shape
        K = M * D
        N = (2 + M) * M

        y = torch.empty((T, D), dtype=x.dtype, device=x.device)
        out_mul = torch.empty((T, N), dtype=torch.float32, device=x.device)
        sqrsum = torch.empty((T,), dtype=torch.float32, device=x.device)

        n_pad = max(16, _pow2_ge(N))
        block_t = 64
        block_d = max(16, min(128, _pow2_ge(D)))
        _hcpre_prenorm_apply_fwd_kernel[(triton.cdiv(T, block_t),)](
            x, pre_mix, hc_fn_c, y, out_mul, sqrsum,
            T, M=M, D=D, N=N, N_PAD=n_pad, BLOCK_T=block_t, BLOCK_D=block_d,
            num_warps=4, num_stages=2,
        )

        pre = torch.empty((T, M), dtype=torch.float32, device=x.device)
        post = torch.empty((T, M), dtype=torch.float32, device=x.device)
        comb = torch.empty((T, M, M), dtype=torch.float32, device=x.device)

        if M == 4 and sinkhorn_iters >= 1:
            sb = 64
            _hcpre_rmsnorm_split_sinkhorn_fwd_m4_kernel[(triton.cdiv(T, sb),)](
                out_mul, sqrsum, hc_scale_c, hc_base_c, pre, post, comb,
                T, K, float(hc_eps), float(norm_eps),
                REPEAT=sinkhorn_iters, BLOCK_T=sb, num_warps=2,
            )
            ctx.save_for_backward(x, pre_mix, hc_fn_c, hc_scale_c, hc_base_c, out_mul, sqrsum)
            ctx.fast_m4 = True
        else:
            from tile_kernels.mhc.pre_split_mixes_kernel import mhc_pre_split_mixes_fwd
            rsqrt = torch.rsqrt(sqrsum.unsqueeze(-1) / K + norm_eps)
            mixes = out_mul * rsqrt
            comb_pre = torch.empty((T, M * M), dtype=torch.float32, device=x.device)
            mhc_pre_split_mixes_fwd(mixes, hc_scale_c, hc_base_c, pre, post, comb_pre, 2.0, hc_eps)
            sinkhorn_fwd(comb_pre.view(T, M, M), sinkhorn_iters, hc_eps, out=comb)
            ctx.save_for_backward(
                x, pre_mix, hc_fn_c, hc_scale_c, hc_base_c, out_mul, sqrsum, mixes, post, comb_pre
            )
            ctx.fast_m4 = False

        ctx.meta = (T, M, D, K, N, sinkhorn_iters, hc_eps, norm_eps)
        return y, pre, post, comb

    @staticmethod
    def backward(ctx, grad_y, grad_pre, grad_post, grad_comb):
        T, M, D, K, N, sinkhorn_iters, hc_eps, norm_eps = ctx.meta

        has_sb_fuse = ctx.fast_m4 and sinkhorn_iters == 20
        if has_sb_fuse:
            x, pre_mix, hc_fn, hc_scale, hc_base, out_mul, sqrsum = ctx.saved_tensors
            has_gp = 1 if grad_pre is not None else 0
            has_gpo = 1 if grad_post is not None else 0
            has_gc = 1 if grad_comb is not None else 0
            gp_c = grad_pre.contiguous().view(T, M) if has_gp else out_mul
            gpo_c = grad_post.contiguous().view(T, M) if has_gpo else out_mul
            gc_c = grad_comb.contiguous().view(T, M * M) if has_gc else out_mul

            d_out_mul = torch.empty_like(out_mul)
            d_sqrsum = torch.empty_like(sqrsum)
            sb = 32
            num_g = triton.cdiv(T, sb)
            ds_part = torch.empty((num_g, 3), dtype=torch.float32, device=x.device)
            db_part = torch.empty((num_g, N), dtype=torch.float32, device=x.device)
            _hcpre_small_bwd_m4_20_kernel[(num_g,)](
                out_mul, sqrsum, hc_scale, hc_base, gp_c, gpo_c, gc_c,
                d_out_mul, d_sqrsum, ds_part, db_part,
                T, K, float(hc_eps), float(norm_eps),
                has_gp, has_gpo, has_gc,
                BLOCK_T=sb, num_warps=1,
            )
            d_scale = torch.empty((3,), dtype=torch.float32, device=x.device)
            d_base = torch.empty((N,), dtype=torch.float32, device=x.device)
        else:
            from tile_kernels.mhc.norm_fn_kernel import mhc_reduce_partials_and_rmsnorm_bwd
            from tile_kernels.mhc.pre_split_mixes_kernel import mhc_pre_split_mixes_bwd

            if ctx.fast_m4:
                x, pre_mix, hc_fn, hc_scale, hc_base, out_mul, sqrsum = ctx.saved_tensors
                rsqrt = torch.rsqrt(sqrsum.unsqueeze(-1) / K + norm_eps)
                mixes = out_mul * rsqrt
                post = 2.0 * torch.sigmoid(mixes[:, M : 2 * M] * hc_scale[1] + hc_base[M : 2 * M])
                comb_pre = mixes[:, 2 * M :] * hc_scale[2] + hc_base[2 * M :]
            else:
                x, pre_mix, hc_fn, hc_scale, hc_base, out_mul, sqrsum, mixes, post, comb_pre = ctx.saved_tensors

            gp_c = (
                grad_pre.contiguous().view(T, M).float()
                if grad_pre is not None
                else torch.zeros((T, M), dtype=torch.float32, device=x.device)
            )
            gpo_c = (
                grad_post.contiguous().view(T, M).float()
                if grad_post is not None
                else torch.zeros((T, M), dtype=torch.float32, device=x.device)
            )
            gc_c = (
                grad_comb.contiguous().view(T, M, M).float()
                if grad_comb is not None
                else torch.zeros((T, M, M), dtype=torch.float32, device=x.device)
            )
            d_comb_pre = sinkhorn_bwd(gc_c, comb_pre.view(T, M, M), sinkhorn_iters, hc_eps).view(T, M * M)
            d_mixes = torch.empty_like(mixes)
            d_scale = torch.empty_like(hc_scale)
            d_base = torch.empty_like(hc_base)
            mhc_pre_split_mixes_bwd(
                gp_c, gpo_c, d_comb_pre, mixes, post, hc_scale, hc_base,
                d_mixes, d_scale, d_base, 2.0,
            )
            d_out_mul = torch.empty((T, 1, N), dtype=torch.float32, device=x.device)
            d_sqrsum = torch.empty((T, 1), dtype=torch.float32, device=x.device)
            mhc_reduce_partials_and_rmsnorm_bwd(
                d_mixes, out_mul.view(T, 1, N), sqrsum.view(T, 1), d_out_mul, d_sqrsum, K, norm_eps,
            )
            d_out_mul = d_out_mul.view(T, N)
            d_sqrsum = d_sqrsum.view(T)
            num_g = 0
            ds_part = d_scale
            db_part = d_base

        # Single-pass mega-fused x_grad + grad_pre_mix + d_fn partials
        has_gy = grad_y is not None
        gy_c = grad_y.contiguous().view(T, D) if has_gy else x
        x_grad = torch.empty_like(x)
        grad_pre_mix = torch.empty((T, M), dtype=torch.float32, device=x.device)
        n_pad = max(16, _pow2_ge(N))
        block_t = 32

        block_d = max(16, min(128, _pow2_ge(D)))
        num_d = triton.cdiv(D, block_d)
        num_warps = 4
        gpm_buf = grad_pre_mix if num_d == 1 else torch.empty((num_d, M, T), dtype=torch.float32, device=x.device)

        eff_splits = max(1, min(20, triton.cdiv(T, block_t)))
        dfn_part = torch.empty((eff_splits, N, K), dtype=torch.float32, device=x.device)
        _hcpre_dx_dfn_apply_bwd_kernel[(eff_splits, M, num_d)](
            x, gy_c, d_out_mul, hc_fn, d_sqrsum, pre_mix,
            x_grad, gpm_buf, dfn_part,
            T, M=M, D=D, N=N, N_PAD=n_pad, SPLIT_T=eff_splits,
            BLOCK_T=block_t, BLOCK_D=block_d, NUM_D=num_d, HAS_GY=has_gy,
            num_warps=num_warps, num_stages=2,
        )

        # Unified deterministic epilogue: reduce d_fn (+ grad_pre_mix if num_d > 1) (+ d_scale/d_base)
        need_gpm_red = num_d > 1
        d_fn = torch.empty((N, K), dtype=torch.float32, device=x.device)
        red_bk = min(256, _pow2_ge(K))
        n_dfn_blks = N * triton.cdiv(K, red_bk)
        n_gpm_blks = triton.cdiv(T, 256) if need_gpm_red else 0
        n_sb_blks = (N + 3) if has_sb_fuse else 0
        _fused_bwd_epilogue_reduce_kernel[(n_dfn_blks + n_gpm_blks + n_sb_blks,)](
            dfn_part, d_fn, gpm_buf, grad_pre_mix,
            ds_part, db_part, d_scale, d_base,
            T, num_g, M=M, K=K, N=N, SPLIT_T=eff_splits, NUM_D=num_d,
            HAS_GY=has_gy, HAS_SB=has_sb_fuse,
            N_DFN_BLKS=n_dfn_blks, N_GPM_BLKS=n_gpm_blks,
            BLOCK_K=red_bk, BLOCK_T=256, BLOCK_G=128,
            num_warps=4,
        )

        return x_grad, grad_pre_mix, d_fn, d_scale, d_base, None, None, None, None


# ---------------------------------------------------------------------------
# 6. Monkeypatch installer (idempotent + reversible)
# ---------------------------------------------------------------------------

_ORIG: dict = {}


def install_tile_mhc_opt(*, install_post: bool = True) -> None:
    """Install ``HcPreTileDeepGEMMOpt`` on V4.1 ``HcPre`` (and ``HcPostTile`` on ``HcPost``)."""
    from torchtitan_npu.models.deepseek_v4_1 import mhc as v41_mhc

    if not getattr(v41_mhc.HcPre, "_tile_mhc_opt", False):
        _ORIG["hcpre_forward"] = v41_mhc.HcPre.forward
        _ORIG["hcpre_tile_fused"] = getattr(v41_mhc.HcPre, "_tile_fused", False)
        _ORIG["hcpre_func_compiled"] = getattr(v41_mhc.HcPre, "_functional_compiled", False)

        def _hcpre_forward(self, x, pre_mix):
            return HcPreTileDeepGEMMOpt.apply(
                x, pre_mix, self.hc_fn, self.hc_scale, self.hc_base,
                self.hc_mult, self.sinkhorn_iters, self.hc_eps, self.norm_eps,
            )

        v41_mhc.HcPre.forward = _hcpre_forward
        v41_mhc.HcPre._tile_mhc_opt = True
        v41_mhc.HcPre._tile_fused = True
        v41_mhc.HcPre._functional_compiled = True

    if install_post and not getattr(v41_mhc.HcPost, "_tile_fused", False):
        from recipes.v41_tile_mhc import HcPostTile

        _ORIG["hcpost_forward"] = v41_mhc.HcPost.forward

        def _hcpost_forward(self, y, residual, post, comb):
            return HcPostTile.apply(y, residual, post, comb)

        v41_mhc.HcPost.forward = _hcpost_forward
        v41_mhc.HcPost._tile_fused = True
        v41_mhc.HcPost._functional_compiled = True


def uninstall_tile_mhc_opt() -> None:
    """Restore original ``HcPre`` / ``HcPost`` forwards."""
    from torchtitan_npu.models.deepseek_v4_1 import mhc as v41_mhc

    if "hcpre_forward" in _ORIG:
        v41_mhc.HcPre.forward = _ORIG.pop("hcpre_forward")
        v41_mhc.HcPre._tile_mhc_opt = False
        v41_mhc.HcPre._tile_fused = _ORIG.pop("hcpre_tile_fused", False)
        v41_mhc.HcPre._functional_compiled = _ORIG.pop("hcpre_func_compiled", False)
    if "hcpost_forward" in _ORIG:
        v41_mhc.HcPost.forward = _ORIG.pop("hcpost_forward")
        v41_mhc.HcPost._tile_fused = False
        v41_mhc.HcPost._functional_compiled = False

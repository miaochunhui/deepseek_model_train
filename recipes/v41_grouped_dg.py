"""CUDA-graph-safe grouped BF16 linear on DeepGEMM SM120 grouped kernels.

Replaces the masked-dense expert loop (``recipes/v41_grouped.py``) with true
grouped BF16 GEMMs:

* forward: ``m_grouped_bf16_gemm_nt_contiguous`` (psum layout),
* input grad: ``m_grouped_bf16_gemm_nn_contiguous`` (psum layout, B = weight),
* weight grad: ``k_grouped_bf16_gemm_tn_contiguous`` (psum layout).

DeepGEMM's contiguous/psum layouts require each expert's rows to start at a
``mk_alignment`` boundary.  The tight row partition produced by the token
dispatcher (``offsets_E`` = exclusive cumulative ends) is converted on device
with pure tensor ops (``searchsorted`` + ``index_copy_`` into a fixed-size
padded buffer and ``index_select`` back), so shapes are static, nothing is
copied to the host and no operation synchronizes the GPU.  The padded psum ends
are computed on device from ``offsets_E`` and passed as the ``grouped_layout``
tensor, which makes forward and backward capturable by
``torch.cuda.CUDAGraph``.

Public API
----------
``GroupedLinearDG.apply(input_RI, weight_EOI, offsets_E) -> [R, O]``
    Same contract as ``GroupedLinearDense``/``torch._grouped_mm``:
    ``input_RI`` [R, I], ``weight_EOI`` [E, O, I] (bf16 or fp32 parameters),
    ``offsets_E`` [E] int32/64 exclusive cumulative row ends; returns bf16.
``install_grouped_linear_dg()``
    Monkeypatches ``torchtitan.models.common.linear.GroupedLinear.forward``
    exactly like ``c4_v41_gpu._install_dense_grouped_linear`` does for the
    dense recipe.
"""

from __future__ import annotations

import os

import torch

import deep_gemm

# SM120 block_m/alignment: 128 keeps BLOCK_M in {64, 128}; can be tuned with
# V41_DG_ALIGN in {32, 64, 128} before any kernel is captured/compiled.
ALIGN = int(os.environ.get("V41_DG_ALIGN", "128"))


def _ensure_align(align: int) -> None:
    # Host-side integer update only (no CUDA work / sync).
    if deep_gemm.get_mk_alignment_for_contiguous_layout() != align:
        deep_gemm.set_mk_alignment_for_contiguous_layout(align)


def _padded_plan(offsets_E: torch.Tensor, R: int, E: int, align: int):
    """Device-only tight->padded row mapping and psum metadata.

    Returns ``(meta, dest, mpad)`` where ``meta[g]`` is the exclusive padded
    end row of group ``g`` (what DeepGEMM's psum layout expects), ``dest[r]``
    is the padded row of tight row ``r`` and ``mpad`` is a static upper bound
    on the padded row count (multiple of ``align``).
    """
    off = offsets_E.to(torch.int64)
    prev = torch.cat([off.new_zeros(1), off[:-1]])
    lens = off - prev
    padded = ((lens + (align - 1)) // align) * align
    starts = torch.cat([off.new_zeros(1), padded.cumsum(0)[:-1]])
    ends = starts + lens  # psum end in padded coordinates
    meta = ends.to(torch.int32).contiguous()

    shift = starts - prev
    rows = torch.arange(R, device=offsets_E.device, dtype=torch.int64)
    # group(r) = first g with off[g] > r; rows beyond offsets[-1] clamp to the
    # last group and land in padding (never read when offsets[-1] == R).
    grp = torch.searchsorted(off, rows, right=True).clamp_(max=E - 1)
    dest = (rows + shift[grp]).contiguous()

    # sum_g align_up(len_g) <= R + E*(align-1) < align_up(R) + E*align
    mpad = ((R + align - 1) // align) * align + E * align
    return meta, dest, mpad


class GroupedLinearDG(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_RI, weight_EOI, offsets_E):
        align = ALIGN
        _ensure_align(align)
        x = input_RI.contiguous()
        weight_orig_dtype = weight_EOI.dtype
        w = weight_EOI.bfloat16().contiguous()
        xb = x.bfloat16()
        E, O, I = w.shape
        R = xb.shape[0]
        device = xb.device

        meta, dest, mpad = _padded_plan(offsets_E, R, E, align)
        x_pad = torch.empty((mpad, I), dtype=torch.bfloat16, device=device)
        x_pad.index_copy_(0, dest, xb)
        out_pad = torch.empty((mpad, O), dtype=torch.bfloat16, device=device)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            x_pad,
            w,
            out_pad,
            meta,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=max(1, R // E),
        )
        out = out_pad.index_select(0, dest)

        ctx.save_for_backward(xb, w, meta, dest)
        ctx.weight_dtype = weight_orig_dtype
        ctx.input_dtype = x.dtype
        ctx.align = align
        ctx.mpad = mpad
        return out

    @staticmethod
    def backward(ctx, grad_out):
        xb, w, meta, dest = ctx.saved_tensors
        E, O, I = w.shape
        R = xb.shape[0]
        device = xb.device
        _ensure_align(ctx.align)
        g = grad_out.contiguous().bfloat16()

        # Stack grad_out and input once in padded layout.
        g_pad = torch.empty((ctx.mpad, O), dtype=torch.bfloat16, device=device)
        g_pad.index_copy_(0, dest, g)
        x_pad = torch.empty((ctx.mpad, I), dtype=torch.bfloat16, device=device)
        x_pad.index_copy_(0, dest, xb)

        # dX: A=g [R, O], B_nn=w [E, O, I] -> A @ B_nn.transpose(1, 2) = g @ w[e]
        dx_pad = torch.empty((ctx.mpad, I), dtype=torch.bfloat16, device=device)
        deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
            g_pad,
            w,
            dx_pad,
            meta,
            use_psum_layout=True,
            ensure_zero_padding=False,
        )
        dX = dx_pad.index_select(0, dest)

        # dW: A=g_pad [Mpad, O], B=x_pad [Mpad, I] -> dW[e] = g_e^T @ x_e [O, I]
        dW = torch.empty((E, O, I), dtype=torch.bfloat16, device=device)
        deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
            g_pad,
            x_pad,
            dW,
            None,
            meta,
            None,
            use_psum_layout=True,
        )

        return dX.to(ctx.input_dtype), dW.to(ctx.weight_dtype), None


def install_grouped_linear_dg() -> None:
    """Replace GroupedLinear.forward with the DeepGEMM grouped implementation."""
    from torchtitan.models.common.linear import GroupedLinear

    if getattr(GroupedLinear, "_dg_grouped", False):
        return

    def _forward(self, input_RI, offsets_E):
        output_shape = self.weight.shape[1:-1]
        weight_EOI = self.weight.flatten(1, -2)
        output_RO = GroupedLinearDG.apply(input_RI, weight_EOI, offsets_E)
        return output_RO.reshape(*output_RO.shape[:-1], *output_shape)

    GroupedLinear.forward = _forward
    GroupedLinear._dg_grouped = True

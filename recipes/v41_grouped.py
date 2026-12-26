"""CUDA-graph-safe grouped linear via per-expert masked dense GEMMs.

``torch._grouped_mm`` in torch 2.15 performs an internal CPU<->CUDA copy and
cannot be captured inside a CUDA graph; it also requires a sync/CPU metadata
path on SM120. For our small expert count (E=8, O=512/256, I=256) we replace
it with E dense bf16 GEMMs over a masked view of the routed rows: every row
belongs to exactly one expert (the router dispatches K assignments per token
and offsets_E partitions the R=T*K rows), so masked_zero rows contribute
exactly zero and the sum over experts is the same grouped matmul. All shapes
are static and offsets stay on device, making forward and backward capturable
by torch.cuda.CUDAGraph.

The extra compute is E/(top_k) = 4x routed-expert FLOPs, which is small versus
the host launch overhead this unlocks on the 40-layer base model.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class GroupedLinearDense(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_RI, weight_EOI, offsets_E):
        x = input_RI.contiguous()
        weight_orig_dtype = weight_EOI.dtype
        w = weight_EOI.bfloat16().contiguous()
        E, O, I = w.shape
        R = x.shape[0]
        xb = x.bfloat16()
        device = x.device
        rows = torch.arange(R, device=device, dtype=torch.int64)
        ends = offsets_E.to(torch.int64)
        starts = torch.cat([ends.new_zeros(1), ends[:-1]])
        out = None
        for e in range(E):
            mask = ((rows >= starts[e]) & (rows < ends[e])).unsqueeze(1)
            masked_x = torch.where(mask, xb, torch.zeros((), dtype=xb.dtype, device=device))
            oe = F.linear(masked_x, w[e])
            out = oe if out is None else out + oe
        ctx.save_for_backward(x, w, starts, ends)
        ctx.weight_dtype = weight_orig_dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w, starts, ends = ctx.saved_tensors
        E, O, I = w.shape
        R = x.shape[0]
        device = x.device
        rows = torch.arange(R, device=device, dtype=torch.int64)
        g = grad_out.contiguous().bfloat16()
        dX = torch.zeros_like(x, dtype=torch.bfloat16)
        dW = torch.empty_like(w)
        for e in range(E):
            mask = ((rows >= starts[e]) & (rows < ends[e])).unsqueeze(1)
            masked_g = torch.where(mask, g, torch.zeros((), dtype=g.dtype, device=device))
            dX = dX + masked_g @ w[e]
            dW[e] = masked_g.transpose(0, 1) @ x
        return dX.to(x.dtype), dW.to(ctx.weight_dtype), None

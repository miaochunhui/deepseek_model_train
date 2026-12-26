"""TileKernels-fused MoE top-k gate for DeepSeek-V4.1 (sqrtsoftplus routing).

V4.1's DeepSeekV41Router computes ``scores = sqrt(softplus(gate(x)))``,
selects the sorted top-k on ``scores + expert_bias``, gathers the unbiased
scores, normalizes the top-k weights (+1e-20) and scales by ``route_scale``.
The eager path emits ~5-8 tiny kernels per layer plus a gather; the TileKernels
``moe_topk_gate_forward/backward`` pair performs the same math in one CUDA
kernel per direction (forward also writes the full unbiased sqrtsoftplus
scores needed by the backward sqrtsoftplus derivative).
"""

from __future__ import annotations

import torch

from tile_kernels.moe.moe_topk_gate_backward_kernel import moe_topk_gate_backward
from tile_kernels.moe.moe_topk_gate_forward_kernel import moe_topk_gate_forward


class MoeTopkGateTile(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits_TE: torch.Tensor,
        bias_E: torch.Tensor | None,
        top_k: int,
        route_scale: float,
    ):
        logits_TE = logits_TE.contiguous()
        T, E = logits_TE.shape
        topk_idx = torch.empty((T, top_k), dtype=torch.int64, device=logits_TE.device)
        topk_weights = torch.empty((T, top_k), dtype=torch.float32, device=logits_TE.device)
        scores_TE = torch.empty_like(logits_TE)
        moe_topk_gate_forward(
            logits_TE,
            top_k,
            False,  # use_shared_as_routed
            0,  # num_shared_experts
            float(route_scale),
            0,  # ep_rank
            scoring_func="sqrtsoftplus",
            bias=bias_E,
            out=(topk_idx, topk_weights),
            scores=scores_TE,
        )
        ctx.save_for_backward(scores_TE, topk_idx, topk_weights)
        ctx.route_scale = float(route_scale)
        ctx.mark_non_differentiable(topk_idx)
        return topk_weights, topk_idx

    @staticmethod
    def backward(ctx, grad_weights, grad_ids):
        scores_TE, topk_idx, topk_weights = ctx.saved_tensors
        grad_logits = moe_topk_gate_backward(
            scores_TE.contiguous(),
            topk_idx.contiguous(),
            topk_weights.contiguous(),
            grad_weights.contiguous().float(),
            ctx.route_scale,
            scoring_func="sqrtsoftplus",
        )
        return grad_logits, None, None, None

"""TileKernels-fused mHC Pre/Post for DeepSeek-V4.1 single-pass mHC.

The reference V4.1 HcPre computes:
  flat = x.flatten(-2).float(); rsqrt = rsqrt(mean(flat^2)+norm_eps)
  mixes = F.linear(flat, hc_fn) * rsqrt
  pre, post, comb = split + sigmoid + Sinkhorn(20 iterations)
  collapsed = sum(pre_mix * x, dim=-2)
and returns (collapsed, pre, post, comb).  The eager/compiled reference emits
hundreds of tiny Triton kernels per HcPre call for the 20 Sinkhorn iterations
(17.8k Triton kernels/step for 40 layers).  Here the split/sinkhorn/apply and
post kernels come from DeepSeek TileKernels (one fused CUDA kernel each per
phase, forward+backward); only the prenorm linear/rsqrt remains as two PyTorch
matmuls so no DeepGEMM dependency is required here.

Numerics mirror the reference operations exactly (same additive epsilon in the
first Sinkhorn normalization, same post_mult=2.0, same fp32 promotion of x and
pre_mix, same bf16 output casts), so loss trajectories stay within bf16
rounding of the compiled reference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tile_kernels.mhc.post_kernel import mhc_post_bwd, mhc_post_fwd
from tile_kernels.mhc.pre_apply_mix_kernel import (
    mhc_pre_apply_mix_bwd,
    mhc_pre_apply_mix_fwd,
)
from tile_kernels.mhc.pre_split_mixes_kernel import (
    mhc_pre_split_mixes_bwd,
    mhc_pre_split_mixes_fwd,
)
from tile_kernels.mhc.sinkhorn_kernel import mhc_sinkhorn_bwd, mhc_sinkhorn_fwd


class HcPreTile(torch.autograd.Function):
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
        T, M, D = x.shape
        K = M * D
        N = (2 + M) * M

        xf = x.view(T, K).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
        linear = F.linear(xf, hc_fn)
        mixes = linear * rsqrt

        pre = torch.zeros((T, M), dtype=torch.float32, device=x.device)
        post = torch.zeros((T, M), dtype=torch.float32, device=x.device)
        comb_pre = torch.zeros((T, M * M), dtype=torch.float32, device=x.device)
        mhc_pre_split_mixes_fwd(
            mixes, hc_scale, hc_base, pre, post, comb_pre, 2.0, hc_eps
        )
        comb = torch.zeros_like(comb_pre)
        mhc_sinkhorn_fwd(
            comb_pre.view(T, M, M), comb.view(T, M, M), sinkhorn_iters, hc_eps
        )

        y = torch.empty((T, D), dtype=x.dtype, device=x.device)
        mhc_pre_apply_mix_fwd(x, pre_mix, y)

        ctx.save_for_backward(
            x, pre_mix, hc_fn, hc_scale, hc_base, rsqrt, linear, mixes, post, comb_pre
        )
        ctx.meta = (T, M, D, K, N, sinkhorn_iters, hc_eps, norm_eps)
        return y, pre, post, comb.view(T, M, M)

    @staticmethod
    def backward(ctx, grad_y, grad_pre, grad_post, grad_comb):
        (
            x,
            pre_mix,
            hc_fn,
            hc_scale,
            hc_base,
            rsqrt,
            linear,
            mixes,
            post,
            comb_pre,
        ) = ctx.saved_tensors
        T, M, D, K, N, sinkhorn_iters, hc_eps, norm_eps = ctx.meta

        # 1) collapse y = sum(pre_mix * x) -> grad_x (accumulated in x_grad) and grad_pre_mix
        x_grad = torch.zeros_like(x)
        if grad_y is None:
            grad_pre_mix = torch.zeros((T, M), dtype=torch.float32, device=x.device)
        else:
            grad_pre_mix = mhc_pre_apply_mix_bwd(
                grad_y.contiguous().view(T, D),
                x,
                pre_mix,
                x_grad,
            ).view(T, M).contiguous()
        # ``pre`` is an output of this layer (consumed as next layer's pre_mix),
        # so only the upstream gradient on ``pre`` enters the split/Sinkhorn path.
        grad_pre_out = (
            grad_pre.contiguous().view(T, M).float()
            if grad_pre is not None
            else torch.zeros((T, M), dtype=torch.float32, device=x.device)
        )

        # 2) Sinkhorn backward then split/sigmoid/scale/base backward
        if grad_comb is None:
            grad_comb = torch.zeros((T, M, M), dtype=torch.float32, device=x.device)
        d_comb_pre = torch.empty_like(comb_pre)
        mhc_sinkhorn_bwd(
            grad_comb.contiguous().view(T, M, M),
            comb_pre.view(T, M, M),
            d_comb_pre.view(T, M, M),
            sinkhorn_iters,
            hc_eps,
        )
        if grad_post is None:
            grad_post = torch.zeros((T, M), dtype=torch.float32, device=x.device)
        d_mixes = torch.empty_like(mixes)
        d_scale = torch.empty_like(hc_scale)
        d_base = torch.empty_like(hc_base)
        mhc_pre_split_mixes_bwd(
            grad_pre_out,
            grad_post.contiguous().view(T, M),
            d_comb_pre,
            mixes,
            post,
            hc_scale,
            hc_base,
            d_mixes,
            d_scale,
            d_base,
            2.0,
        )

        # 3) mixes = F.linear(xf, hc_fn) * rsqrt
        d_linear = d_mixes * rsqrt
        d_rsqrt = (d_mixes * linear).sum(dim=-1, keepdim=True)
        xf = x.view(T, K).float()
        d_mean = -0.5 * (rsqrt**3) * d_rsqrt
        d_xf_rms = xf * ((2.0 / K) * d_mean)
        d_xf_linear = torch.mm(d_linear, hc_fn)
        d_xf = d_xf_linear + d_xf_rms
        d_fn = torch.mm(d_linear.t(), xf)

        x_grad = (x_grad.float() + d_xf.view(T, M, D)).to(x.dtype)
        return x_grad, grad_pre_mix, d_fn, d_scale, d_base, None, None, None, None


class HcPreTileDeepGEMM(torch.autograd.Function):
    """HcPre using DeepGEMM SM120 tf32_hc_prenorm_gemm + TileKernels mHC ops."""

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
        import deep_gemm
        from tile_kernels.mhc.norm_fn_kernel import (
            default_n_splits,
            mhc_reduce_partials_and_rmsnorm_fwd,
        )

        assert x.ndim == 3 and x.shape[1] == hc_mult, f"bad HcPre x shape {tuple(x.shape)}"
        x = x.contiguous()
        pre_mix = pre_mix.contiguous().float()
        T, M, D = x.shape
        K = M * D
        N = (2 + M) * M
        splits = default_n_splits(K)
        hc_fn_c = hc_fn.contiguous().float()

        d = torch.empty((splits, T, N), dtype=torch.float32, device=x.device)
        s = torch.empty((splits, T), dtype=torch.float32, device=x.device)
        deep_gemm.tf32_hc_prenorm_gemm(
            x.view(T, K), hc_fn_c, d, s, num_splits=splits
        )
        out_mul = torch.empty((T, 1, N), dtype=torch.float32, device=x.device)
        sqrsum = torch.empty((T, 1), dtype=torch.float32, device=x.device)
        mixes = torch.empty((T, N), dtype=torch.float32, device=x.device)
        mhc_reduce_partials_and_rmsnorm_fwd(
            d.view(splits, T, 1, N),
            s.view(splits, T, 1),
            out_mul,
            sqrsum,
            mixes,
            K,
            norm_eps,
            splits,
        )

        pre = torch.zeros((T, M), dtype=torch.float32, device=x.device)
        post = torch.zeros((T, M), dtype=torch.float32, device=x.device)
        comb_pre = torch.zeros((T, M * M), dtype=torch.float32, device=x.device)
        mhc_pre_split_mixes_fwd(
            mixes, hc_scale, hc_base, pre, post, comb_pre, 2.0, hc_eps
        )
        comb = torch.zeros_like(comb_pre)
        mhc_sinkhorn_fwd(
            comb_pre.view(T, M, M), comb.view(T, M, M), sinkhorn_iters, hc_eps
        )
        y = torch.empty((T, D), dtype=x.dtype, device=x.device)
        mhc_pre_apply_mix_fwd(x, pre_mix, y)

        ctx.save_for_backward(
            x, pre_mix, hc_fn_c, hc_scale, hc_base, out_mul, sqrsum, mixes, post, comb_pre
        )
        ctx.meta = (T, M, D, K, N, sinkhorn_iters, hc_eps, norm_eps)
        return y, pre, post, comb.view(T, M, M)

    @staticmethod
    def backward(ctx, grad_y, grad_pre, grad_post, grad_comb):
        from tile_kernels.mhc.norm_fn_kernel import (
            mhc_reduce_partials_and_rmsnorm_bwd,
        )

        (
            x,
            pre_mix,
            hc_fn,
            hc_scale,
            hc_base,
            out_mul,
            sqrsum,
            mixes,
            post,
            comb_pre,
        ) = ctx.saved_tensors
        T, M, D, K, N, sinkhorn_iters, hc_eps, norm_eps = ctx.meta

        x_grad = torch.zeros_like(x)
        if grad_y is None:
            grad_pre_mix = torch.zeros((T, M), dtype=torch.float32, device=x.device)
        else:
            grad_pre_mix = mhc_pre_apply_mix_bwd(
                grad_y.contiguous().view(T, D), x, pre_mix, x_grad
            ).view(T, M).contiguous()
        grad_pre_out = (
            grad_pre.contiguous().view(T, M).float()
            if grad_pre is not None
            else torch.zeros((T, M), dtype=torch.float32, device=x.device)
        )

        if grad_comb is None:
            grad_comb = torch.zeros((T, M, M), dtype=torch.float32, device=x.device)
        d_comb_pre = torch.empty_like(comb_pre)
        mhc_sinkhorn_bwd(
            grad_comb.contiguous().view(T, M, M),
            comb_pre.view(T, M, M),
            d_comb_pre.view(T, M, M),
            sinkhorn_iters,
            hc_eps,
        )
        if grad_post is None:
            grad_post = torch.zeros((T, M), dtype=torch.float32, device=x.device)
        d_mixes = torch.empty_like(mixes)
        d_scale = torch.empty_like(hc_scale)
        d_base = torch.empty_like(hc_base)
        mhc_pre_split_mixes_bwd(
            grad_pre_out,
            grad_post.contiguous().view(T, M),
            d_comb_pre,
            mixes,
            post,
            hc_scale,
            hc_base,
            d_mixes,
            d_scale,
            d_base,
            2.0,
        )

        d_out_mul = torch.empty_like(out_mul)
        d_sqrsum = torch.empty_like(sqrsum)
        mhc_reduce_partials_and_rmsnorm_bwd(
            d_mixes,
            out_mul,
            sqrsum,
            d_out_mul,
            d_sqrsum,
            K,
            norm_eps,
        )
        xf = x.view(T, K).float()
        d_out_mul2 = d_out_mul.view(T, N)
        d_xf = torch.matmul(d_out_mul2, hc_fn)
        d_xf.addcmul_((2.0 * d_sqrsum.view(T, 1)).float(), xf)
        d_fn = torch.matmul(d_out_mul2.t(), xf)
        x_grad = (x_grad.float() + d_xf.view(T, M, D)).to(x.dtype)
        return x_grad, grad_pre_mix, d_fn, d_scale, d_base, None, None, None, None


class HcPostTile(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor):
        T, D = y.shape
        M = residual.shape[1]
        y = y.contiguous()
        residual = residual.contiguous()
        post = post.contiguous().float()
        comb = comb.contiguous().float()
        y4 = y.view(1, T, D)
        r4 = residual.view(1, T, M, D)
        p4 = post.view(1, T, M, 1)
        c4 = comb.view(1, T, M, M)
        out = mhc_post_fwd(y4, r4, p4, c4)
        ctx.save_for_backward(y4, r4, p4, c4)
        return out.view(T, M, D)

    @staticmethod
    def backward(ctx, grad_out):
        y4, r4, p4, c4 = ctx.saved_tensors
        T, M, D = r4.shape[1], r4.shape[2], r4.shape[3]
        gx, gr, gp, gc = mhc_post_bwd(
            y4, r4, p4, c4, grad_out.contiguous().view(1, T, M, D)
        )
        return gx.view(T, D), gr.view(T, M, D), gp.view(T, M), gc.view(T, M, M)

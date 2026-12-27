"""Correctness, CUDA Graph and timing test for recipes.v41_grouped_dg.

Run on the pod with the standard env prefix inside `flock /work/gpu.lock`.
"""

import os
import sys
import time

import torch

sys.path.insert(0, "/work/repo")

from recipes.v41_grouped import GroupedLinearDense  # noqa: E402
from recipes.v41_grouped_dg import GroupedLinearDG  # noqa: E402

torch.manual_seed(42)


def make_offsets(counts):
    t = torch.tensor(counts, dtype=torch.int64, device="cuda")
    return t.cumsum(0).to(torch.int32)


def diff_stats(name, a, b):
    d = (a.float() - b.float()).abs()
    ref = b.float().abs().mean().clamp_min(1e-12)
    rel_l2 = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)
    print(
        f"{name:10s} max_abs={d.max().item():.4e} mean_abs={d.mean().item():.4e} "
        f"ref_absmean={ref.item():.4e} rel_mean={(d.mean().item() / ref.item()):.4e} "
        f"rel_l2={rel_l2.item():.4e}",
        flush=True,
    )
    return d, rel_l2.item()


def run_one(name, R, E, O, I, counts, weight_dtype=torch.float32):
    x0 = (torch.randn(R, I, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w0 = (torch.randn(E, O, I, device="cuda", dtype=torch.float32) * 0.02).to(weight_dtype)
    g0 = (torch.randn(R, O, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    offs = make_offsets(counts)
    assert int(offs[-1]) == R, (offs, R)

    def run(fn):
        x = x0.clone().requires_grad_()
        w = w0.clone().requires_grad_()
        y = fn(x, w, offs)
        y.backward(g0)
        return y.detach(), x.grad.detach(), w.grad.detach()

    y_ref, dx_ref, dw_ref = run(GroupedLinearDense.apply)
    y_dg, dx_dg, dw_dg = run(GroupedLinearDG.apply)
    torch.cuda.synchronize()
    print(f"== {name} R={R} E={E} O={O} I={I} counts={counts} wdtype={weight_dtype} ==", flush=True)
    d_y, r_y = diff_stats("y", y_dg, y_ref)
    d_dx, r_dx = diff_stats("dX", dx_dg, dx_ref)
    d_dw, r_dw = diff_stats("dW", dw_dg, dw_ref)
    assert torch.isfinite(y_dg).all() and torch.isfinite(dx_dg).all() and torch.isfinite(dw_dg).all()
    # bf16 tolerance: outputs/dX accumulate one expert per row (match within 1e-2
    # pointwise); dW sums ~2048 rows per expert and differs only by bf16 rounding
    # order (relative L2 < 5e-3, i.e. < 1 bf16 ulp-scale on the norm).
    assert torch.allclose(y_dg.float(), y_ref.float(), rtol=1.6e-2, atol=2e-2), (d_y.max().item(),)
    assert torch.allclose(dx_dg.float(), dx_ref.float(), rtol=1.6e-2, atol=2e-2), (d_dx.max().item(),)
    assert r_dw < 5e-3, r_dw
    return x0, w0, g0, offs


def cuda_graph_test(x0, w0, g0, offs, name=""):
    R, I = x0.shape
    E, O, _ = w0.shape
    device = x0.device
    # Warmup on a side stream with separate tensors (compiles DeepGEMM kernels
    # and populates caches before capture, torch.cuda.graph's recommended flow).
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            wx = x0.detach().clone().requires_grad_()
            ww = w0.detach().clone().requires_grad_()
            y = GroupedLinearDG.apply(wx, ww, offs)
            y.backward(g0)
            _ = (wx.grad, ww.grad)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    sx = x0.detach().clone().requires_grad_()
    sw = w0.detach().clone().requires_grad_()
    sgo = g0.clone()
    soffs = offs.clone()
    sx.grad = torch.zeros_like(sx)
    sw.grad = torch.zeros_like(sw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sy = GroupedLinearDG.apply(sx, sw, soffs)
        sy.backward(sgo)
    torch.cuda.synchronize()

    # New routing (including empty experts and a skewed tail) + new data.
    if E == 8:
        new_counts = [3000, 0, 2000, 2500, 1000, 0, 4000, R - 12500]
    else:
        new_counts = [max(1, R // E)] * E
        new_counts[0] += R - sum(new_counts)
    assert sum(new_counts) == R and all(c >= 0 for c in new_counts), new_counts
    new_offs = make_offsets(new_counts).to(soffs.dtype)
    nx = (torch.randn_like(x0) * 0.7).contiguous()
    nw = (w0.float() * 0.9 + 0.01).to(w0.dtype).contiguous()
    ng = (torch.randn_like(g0) * 0.6).contiguous()
    with torch.no_grad():
        sx.copy_(nx)
        sw.copy_(nw)
        sgo.copy_(ng)
        soffs.copy_(new_offs)
        sx.grad.zero_()
        sw.grad.zero_()
    graph.replay()
    torch.cuda.synchronize()

    rx = nx.clone().requires_grad_()
    rw = nw.clone().requires_grad_()
    y_ref = GroupedLinearDense.apply(rx, rw, new_offs)
    y_ref.backward(ng)
    d_y = (sy.float() - y_ref.float()).abs().max().item()
    d_dx = (sx.grad.float() - rx.grad.float()).abs().max().item()
    d_dw = (sw.grad.float() - rw.grad.float()).abs().max().item()
    r_dw = ((sw.grad.float() - rw.grad.float()).norm() / rw.grad.float().norm().clamp_min(1e-12)).item()
    print(f"CUDA_GRAPH {name}: replay max_abs y={d_y:.4e} dX={d_dx:.4e} dW={d_dw:.4e} dW_rel_l2={r_dw:.4e}", flush=True)
    assert d_y < 5e-2 and d_dx < 5e-2 and r_dw < 5e-3


def bench(fn, warmup=5, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def timing(name, R, E, O, I, counts, wdtype=torch.float32):
    x0 = (torch.randn(R, I, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w0 = (torch.randn(E, O, I, device="cuda", dtype=torch.float32) * 0.02).to(wdtype)
    g0 = (torch.randn(R, O, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    offs = make_offsets(counts)

    def mk(fn):
        x = x0.clone().requires_grad_()
        w = w0.clone().requires_grad_()

        def step():
            if x.grad is not None:
                x.grad = None
            if w.grad is not None:
                w.grad = None
            y = fn(x, w, offs)
            y.backward(g0)

        return step

    dense = mk(GroupedLinearDense.apply)
    dg = mk(GroupedLinearDG.apply)
    td = bench(dense)
    tg = bench(dg)
    print(f"TIMING {name} dense_fwd_bwd={td:.3f}ms dg_fwd_bwd={tg:.3f}ms speedup={td/tg:.2f}x", flush=True)
    return td, tg


def main():
    # base40_v32k MoE: dim=256, moe_inter_dim=256, E=8, top_k=2, MB4*seq2048 => T=8192, R=T*top_k=16384.
    R = 8192 * 2
    E = 8
    balanced = [R // E] * E
    w13 = run_one("w13", R, E, 512, 256, balanced, torch.float32)
    w2 = run_one("w2", R, E, 256, 256, balanced, torch.float32)
    # Also bf16 weights and skewed / empty-expert routing.
    run_one("w13_bf16", R, E, 512, 256, balanced, torch.bfloat16)
    skew = [5000, 0, 3000, 2000, 0, 4384, 2000, 0]
    assert sum(skew) == R
    run_one("w13_skew", R, E, 512, 256, skew, torch.float32)
    run_one("w2_skew", R, E, 256, 256, skew, torch.float32)

    cuda_graph_test(*w13, name="w13")
    cuda_graph_test(*w2, name="w2")

    timing("w13", R, E, 512, 256, balanced, torch.float32)
    timing("w2", R, E, 256, 256, balanced, torch.float32)
    print("ALL_PASS", flush=True)


if __name__ == "__main__":
    main()

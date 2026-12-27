#!/usr/bin/env python3
"""Accuracy, CUDA-Graph, 30x-repeatability, and cold-L2 AAAA/BBBB SOL benchmarks
for recipes/v41_tile_mhc_opt.py (HcPreTileDeepGEMMOpt).

Run inside the GPU pod under flock /work/gpu.lock:
  /work/venv/bin/python /work/bench/test_mhc_opt.py
"""

from __future__ import annotations

import os
import sys

for p in ("/work/repo", "/work/torchtitan-npu", "/work/TileKernels", "/work/bench"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import torch
import triton

from recipes.c4_v41_gpu import _hcpre_forward_functional
from recipes.v41_tile_mhc import HcPreTileDeepGEMM
from recipes.v41_tile_mhc_opt import (
    HcPreTileDeepGEMMOpt,
    hcpre_dfn_bwd,
    hcpre_dx_apply_bwd,
    install_tile_mhc_opt,
    sinkhorn_bwd,
    sinkhorn_fwd,
    uninstall_tile_mhc_opt,
)
from tile_kernels.mhc.sinkhorn_kernel import mhc_sinkhorn_bwd, mhc_sinkhorn_fwd

PEAK_BW_GBS = 703.4  # Measured RTX PRO 4500 SM120 1:1 copy GDDR7 achievable BW (GB/s)
PEAK_READ_GBS = 736.7  # Measured RTX PRO 4500 SM120 read-only GDDR7 achievable BW (GB/s)


def _sleep_cycles(us: float) -> int:
    try:
        from cuda.bindings import runtime as cudart

        dev = torch.cuda.current_device()
        err, khz = cudart.cudaDeviceGetAttribute(
            cudart.cudaDeviceAttr.cudaDevAttrClockRate, int(dev)
        )
        if int(err) == 0 and khz > 0:
            return max(1, int(round(us * khz / 1000.0)))
    except Exception:
        pass
    return max(1, int(round(us * 2700.0)))


def _ref_sinkhorn(x: torch.Tensor, iters: int = 20, eps: float = 1e-6) -> torch.Tensor:
    c = torch.exp(x - x.amax(dim=-1, keepdim=True))
    c = c / c.sum(dim=-1, keepdim=True) + eps
    c = c / (c.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        c = c / (c.sum(dim=-1, keepdim=True) + eps)
        c = c / (c.sum(dim=-2, keepdim=True) + eps)
    return c


def make_inputs(T: int, M: int = 4, D: int = 256, seed: int = 42):
    g = torch.Generator(device="cuda").manual_seed(seed)
    N = (2 + M) * M
    K = M * D
    x0 = torch.randn((T, M, D), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    pm0 = torch.softmax(torch.randn((T, M), device="cuda", dtype=torch.float32, generator=g), dim=-1)
    fn0 = torch.randn((N, K), device="cuda", dtype=torch.float32, generator=g) * 0.02
    sc0 = torch.randn((3,), device="cuda", dtype=torch.float32, generator=g) * 0.1 + 1.0
    ba0 = torch.randn((N,), device="cuda", dtype=torch.float32, generator=g) * 0.1
    gy = torch.randn((T, D), device="cuda", dtype=torch.bfloat16, generator=g)
    gp = torch.randn((T, M), device="cuda", dtype=torch.float32, generator=g) * 0.1
    gpo = torch.randn((T, M), device="cuda", dtype=torch.float32, generator=g) * 0.1
    gc = torch.randn((T, M, M), device="cuda", dtype=torch.float32, generator=g) * 0.1
    return x0, pm0, fn0, sc0, ba0, gy, gp, gpo, gc


def run_fwd_bwd(fn_call, x0, pm0, fn0, sc0, ba0, gy, gp, gpo, gc):
    x = x0.clone().detach().requires_grad_(True)
    pm = pm0.clone().detach().requires_grad_(True)
    fn = fn0.clone().detach().requires_grad_(True)
    sc = sc0.clone().detach().requires_grad_(True)
    ba = ba0.clone().detach().requires_grad_(True)
    outs = fn_call(x, pm, fn, sc, ba)
    grads = (gy, gp, gpo, gc)
    valid_outs = [o for o, g in zip(outs, grads) if g is not None]
    valid_grads = [g for g in grads if g is not None]
    torch.autograd.backward(valid_outs, valid_grads)
    return tuple(o.detach() for o in outs), (x.grad, pm.grad, fn.grad, sc.grad, ba.grad)


def test_sinkhorn_unit():
    print("\n=== 1. Sinkhorn Unit Accuracy ===")
    torch.manual_seed(0)
    for T in (1, 17, 127, 8192):
        for scale in (1.0, 10.0, 30.0):
            x = (torch.randn(T, 4, 4, device="cuda", dtype=torch.float32) * scale).requires_grad_(True)
            go = torch.randn(T, 4, 4, device="cuda", dtype=torch.float32)
            y_ref = _ref_sinkhorn(x, 20, 1e-6)
            y_ref.backward(go)
            gi_ref = x.grad.clone()

            y_opt = sinkhorn_fwd(x.detach(), 20, 1e-6)
            gi_opt = sinkhorn_bwd(go, x.detach(), 20, 1e-6)
            fd = (y_opt - y_ref.detach()).abs().max().item()
            bd = (gi_opt - gi_ref).abs().max().item()
            assert fd < 2e-6, f"sinkhorn_fwd T={T} scale={scale} max_diff={fd}"
            assert bd < 5e-6, f"sinkhorn_bwd T={T} scale={scale} max_diff={bd}"
            if T == 8192:
                print(f"  T={T} scale={scale:4.1f}: fwd_max={fd:.2e} bwd_max={bd:.2e} PASS")
    print("  all shapes/scales PASS")


def test_standalone_bwd_kernels():
    print("\n=== 2. Standalone hcpre_dx_apply_bwd & hcpre_dfn_bwd Accuracy ===")
    for T in (1, 17, 1024, 8192):
        M, D = 4, 256
        K, N = M * D, (2 + M) * M
        x0, pm0, fn0, _, _, gy, _, _, _ = make_inputs(T, M, D, seed=100 + T)
        dom = torch.randn((T, N), device="cuda", dtype=torch.float32) * 0.1
        dss = torch.randn((T,), device="cuda", dtype=torch.float32) * 1e-3

        xf = x0.view(T, K).float()
        dx_ref = (
            (dom @ fn0 + (2.0 * dss.view(T, 1)) * xf).view(T, M, D)
            + pm0.unsqueeze(-1) * gy.float().unsqueeze(1)
        ).to(torch.bfloat16)
        gpm_ref = (gy.float().unsqueeze(1) * x0.float()).sum(dim=-1)
        dfn_ref = dom.t() @ xf

        dx_opt, gpm_opt = hcpre_dx_apply_bwd(x0, gy, dom, fn0, dss, pm0)
        dfn_opt = hcpre_dfn_bwd(dom, x0)

        dx_err = (dx_opt.float() - dx_ref.float()).abs().max().item()
        gpm_err = (gpm_opt - gpm_ref).abs().max().item()
        dfn_err = (dfn_opt - dfn_ref).abs().max().item()
        dfn_rel = dfn_err / (dfn_ref.abs().max().item() + 1e-12)
        assert dx_err <= 2e-2, f"dx_apply T={T} err={dx_err}"
        assert gpm_err <= 5e-4, f"gpm T={T} err={gpm_err}"
        assert dfn_rel <= 2e-3, f"dfn T={T} rel={dfn_rel}"

        # Also test grad_y=None
        dx_ngy_ref = (dom @ fn0 + (2.0 * dss.view(T, 1)) * xf).view(T, M, D).to(torch.bfloat16)
        dx_ngy, gpm_ngy = hcpre_dx_apply_bwd(x0, None, dom, fn0, dss, pm0)
        assert (dx_ngy.float() - dx_ngy_ref.float()).abs().max().item() <= 2e-2
        assert gpm_ngy.abs().max().item() == 0.0

        if T == 8192:
            print(
                f"  T={T}: dx_max={dx_err:.3e} gpm_max={gpm_err:.3e} "
                f"dfn_max={dfn_err:.3e} (rel={dfn_rel:.3e}) grad_y=None=PASS"
            )
    print("  all shapes PASS")


def test_full_accuracy():
    print("\n=== 3. Full HcPreTileDeepGEMMOpt vs Compiled Ref & HcPreTileDeepGEMM ===")
    compiled_ref = torch.compile(_hcpre_forward_functional, fullgraph=True)

    # Base40 shape
    T, M, D = 8192, 4, 256
    x0, pm0, fn0, sc0, ba0, gy, gp, gpo, gc = make_inputs(T, M, D, seed=42)
    ref_out, ref_g = run_fwd_bwd(
        lambda x, pm, fn, sc, ba: compiled_ref(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6),
        x0, pm0, fn0, sc0, ba0, gy, gp, gpo, gc,
    )
    dg_out, dg_g = run_fwd_bwd(
        lambda x, pm, fn, sc, ba: HcPreTileDeepGEMM.apply(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6),
        x0, pm0, fn0, sc0, ba0, gy, gp, gpo, gc,
    )
    opt_out, opt_g = run_fwd_bwd(
        lambda x, pm, fn, sc, ba: HcPreTileDeepGEMMOpt.apply(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6),
        x0, pm0, fn0, sc0, ba0, gy, gp, gpo, gc,
    )

    print("  [vs compiled_ref]")
    fwd_names = ["y", "pre", "post", "comb"]
    bwd_names = ["dx", "dpm", "dfn", "dsc", "dba"]
    max_metrics = {}
    for nm, a, b in zip(fwd_names, ref_out, opt_out):
        d = (a.float() - b.float()).abs()
        rel = d.max().item() / (a.float().abs().max().item() + 1e-12)
        max_metrics[f"fwd_{nm}"] = (d.max().item(), rel)
        print(f"    fwd {nm:5s}: max={d.max().item():.3e}  rel={rel:.3e}")
    for nm, a, b in zip(bwd_names, ref_g, opt_g):
        d = (a.float() - b.float()).abs()
        rel = d.max().item() / (a.float().abs().max().item() + 1e-12)
        max_metrics[f"bwd_{nm}"] = (d.max().item(), rel)
        print(f"    bwd {nm:5s}: max={d.max().item():.3e}  rel={rel:.3e}")

    print("  [vs HcPreTileDeepGEMM]")
    for nm, a, b in zip(fwd_names, dg_out, opt_out):
        d = (a.float() - b.float()).abs()
        rel = d.max().item() / (a.float().abs().max().item() + 1e-12)
        print(f"    fwd {nm:5s}: max={d.max().item():.3e}  rel={rel:.3e}")
    for nm, a, b in zip(bwd_names, dg_g, opt_g):
        d = (a.float() - b.float()).abs()
        rel = d.max().item() / (a.float().abs().max().item() + 1e-12)
        print(f"    bwd {nm:5s}: max={d.max().item():.3e}  rel={rel:.3e}")

    # Strict tolerance assertions (matching bf16/tf32 precision)
    assert max_metrics["fwd_y"][1] < 5e-3
    assert max_metrics["fwd_pre"][1] < 1e-3
    assert max_metrics["fwd_post"][1] < 1e-3
    assert max_metrics["fwd_comb"][1] < 1e-3
    assert max_metrics["bwd_dx"][1] < 8e-3
    assert max_metrics["bwd_dpm"][1] < 1e-4
    assert max_metrics["bwd_dfn"][1] < 2e-3
    assert max_metrics["bwd_dsc"][1] < 2e-3
    assert max_metrics["bwd_dba"][1] < 2e-3

    # Edge shapes (including D=512 multi-tile path) & None upstream grads
    for Te, De in ((1, 256), (17, 256), (1024, 256), (128, 512)):
        xe, pme, fne, sce, bae, gye, gpe, gpoe, gce = make_inputs(Te, M, De, seed=Te + De)
        ro, rg = run_fwd_bwd(
            lambda x, pm, fn, sc, ba: _hcpre_forward_functional(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6),
            xe, pme, fne, sce, bae, gye, gpe, gpoe, gce,
        )
        oo, og = run_fwd_bwd(
            lambda x, pm, fn, sc, ba: HcPreTileDeepGEMMOpt.apply(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6),
            xe, pme, fne, sce, bae, gye, gpe, gpoe, gce,
        )
        for a, b in zip(ro, oo):
            assert (a.float() - b.float()).abs().max().item() / (a.float().abs().max().item() + 1e-6) < 1e-2
        for a, b in zip(rg, og):
            assert (a.float() - b.float()).abs().max().item() / (a.float().abs().max().item() + 1e-6) < 1e-2

    # None grad subsets
    xe, pme, fne, sce, bae, gye, gpe, gpoe, gce = make_inputs(256, M, D, seed=7)
    for mask_idx in range(4):
        gs = [gye, gpe, gpoe, gce]
        gs[mask_idx] = None
        ro, rg = run_fwd_bwd(
            lambda x, pm, fn, sc, ba: _hcpre_forward_functional(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6),
            xe, pme, fne, sce, bae, *gs,
        )
        oo, og = run_fwd_bwd(
            lambda x, pm, fn, sc, ba: HcPreTileDeepGEMMOpt.apply(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6),
            xe, pme, fne, sce, bae, *gs,
        )
        for a, b in zip(rg, og):
            a_v = torch.zeros_like(b) if a is None else a
            assert (a_v.float() - b.float()).abs().max().item() / (a_v.float().abs().max().item() + 1e-5) < 1e-2

    # Module install hook test
    from torchtitan_npu.models.deepseek_v4_1 import mhc as v41_mhc

    mod = v41_mhc.HcPre(v41_mhc.HcPre.Config(hc_mult=M, dim=D, sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6)).cuda()
    with torch.no_grad():
        mod.hc_fn.copy_(fn0)
        mod.hc_scale.copy_(sc0)
        mod.hc_base.copy_(ba0)
    x_ref = xe.clone().requires_grad_(True)
    pm_ref = pme.clone().requires_grad_(True)
    o_ref = mod(x_ref, pm_ref)
    torch.autograd.backward(o_ref, (gye, gpe, gpoe, gce))
    ref_fn_g = mod.hc_fn.grad.clone()
    mod.zero_grad()

    install_tile_mhc_opt()
    install_tile_mhc_opt()  # idempotent
    assert getattr(v41_mhc.HcPre, "_tile_mhc_opt", False)
    x_opt = xe.clone().requires_grad_(True)
    pm_opt = pme.clone().requires_grad_(True)
    o_opt = mod(x_opt, pm_opt)
    torch.autograd.backward(o_opt, (gye, gpe, gpoe, gce))
    assert (o_opt[0].float() - o_ref[0].float()).abs().max().item() < 1e-2
    assert (mod.hc_fn.grad - ref_fn_g).abs().max().item() / (ref_fn_g.abs().max().item() + 1e-6) < 2e-3
    uninstall_tile_mhc_opt()
    assert not getattr(v41_mhc.HcPre, "_tile_mhc_opt", False)
    print("  edge shapes + None grads + install_tile_mhc_opt() hook PASS")
    return max_metrics


def test_cudagraph_and_repeatability():
    print("\n=== 4. CUDA Graph Capture + Replay & 30x Repeatability ===")
    T, M, D = 8192, 4, 256
    x0, pm0, fn0, sc0, ba0, gy, gp, gpo, gc = make_inputs(T, M, D, seed=42)

    # Eager baseline run
    eager_out, eager_g = run_fwd_bwd(
        lambda x, pm, fn, sc, ba: HcPreTileDeepGEMMOpt.apply(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6),
        x0, pm0, fn0, sc0, ba0, gy, gp, gpo, gc,
    )

    # 30x eager repeatability
    for i in range(30):
        o, g = run_fwd_bwd(
            lambda x, pm, fn, sc, ba: HcPreTileDeepGEMMOpt.apply(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6),
            x0, pm0, fn0, sc0, ba0, gy, gp, gpo, gc,
        )
        for a, b in zip(eager_out, o):
            assert torch.equal(a, b), f"eager repeat {i} fwd mismatch"
        for a, b in zip(eager_g, g):
            assert torch.equal(a, b), f"eager repeat {i} bwd mismatch"

    # CUDA Graph capture + replay (fwd + bwd)
    sx = x0.clone().detach().requires_grad_(True)
    spm = pm0.clone().detach().requires_grad_(True)
    sfn = fn0.clone().detach().requires_grad_(True)
    ssc = sc0.clone().detach().requires_grad_(True)
    sba = ba0.clone().detach().requires_grad_(True)
    sgy = gy.clone()
    sgp = gp.clone()
    sgpo = gpo.clone()
    sgc = gc.clone()

    # Warmup on capture stream
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            sx.grad = spm.grad = sfn.grad = ssc.grad = sba.grad = None
            outs = HcPreTileDeepGEMMOpt.apply(sx, spm, sfn, ssc, sba, M, 20, 1e-6, 1e-6)
            torch.autograd.backward(outs, (sgy, sgp, sgpo, sgc))
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    g_cap = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cap, stream=stream):
        sx.grad = spm.grad = sfn.grad = ssc.grad = sba.grad = None
        cap_outs = HcPreTileDeepGEMMOpt.apply(sx, spm, sfn, ssc, sba, M, 20, 1e-6, 1e-6)
        torch.autograd.backward(cap_outs, (sgy, sgp, sgpo, sgc))
    torch.cuda.synchronize()

    # Replay 30x with identical inputs -> bitwise diff == 0 vs eager
    max_cg_diff = 0.0
    for i in range(30):
        with torch.no_grad():
            sx.copy_(x0)
            spm.copy_(pm0)
            sfn.copy_(fn0)
            ssc.copy_(sc0)
            sba.copy_(ba0)
            sgy.copy_(gy)
            sgp.copy_(gp)
            sgpo.copy_(gpo)
            sgc.copy_(gc)
        g_cap.replay()
        torch.cuda.synchronize()
        for a, b in zip(eager_out, cap_outs):
            d = (a.float() - b.float()).abs().max().item()
            max_cg_diff = max(max_cg_diff, d)
            assert d == 0.0, f"cudagraph replay {i} fwd diff={d}"
        for a, b in zip(eager_g, (sx.grad, spm.grad, sfn.grad, ssc.grad, sba.grad)):
            d = (a.float() - b.float()).abs().max().item()
            max_cg_diff = max(max_cg_diff, d)
            assert d == 0.0, f"cudagraph replay {i} bwd diff={d}"

    # Verify fresh inputs mutate outputs properly on replay
    x1, pm1, fn1, sc1, ba1, gy1, gp1, gpo1, gc1 = make_inputs(T, M, D, seed=99)
    eager1_out, eager1_g = run_fwd_bwd(
        lambda x, pm, fn, sc, ba: HcPreTileDeepGEMMOpt.apply(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6),
        x1, pm1, fn1, sc1, ba1, gy1, gp1, gpo1, gc1,
    )
    with torch.no_grad():
        sx.copy_(x1); spm.copy_(pm1); sfn.copy_(fn1); ssc.copy_(sc1); sba.copy_(ba1)
        sgy.copy_(gy1); sgp.copy_(gp1); sgpo.copy_(gpo1); sgc.copy_(gc1)
    g_cap.replay()
    torch.cuda.synchronize()
    for a, b in zip(eager1_out, cap_outs):
        assert torch.equal(a, b), "cudagraph replay fresh-input fwd mismatch"
    for a, b in zip(eager1_g, (sx.grad, spm.grad, sfn.grad, ssc.grad, sba.grad)):
        assert torch.equal(a, b), "cudagraph replay fresh-input bwd mismatch"

    print(f"  CUDA Graph capture+replay diff vs eager = {max_cg_diff:.1f}, 30x repeat diff = 0.0 PASS")


def bench_aaaa_bbbb_events(
    fn_a,
    fn_b,
    *,
    groups: int = 4,
    group_size: int = 8,
    flush_mb: int = 256,
    use_sleep: bool = True,
) -> tuple[float, float]:
    """Cold-L2 AAAA BBBB alternating CUDA-event benchmark (discards 1st call per group)."""
    flush = torch.empty(flush_mb * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    sleep_cy = _sleep_cycles(1000.0) if use_sleep else 0
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn_a()
            fn_b()
        stream.synchronize()

        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        times_a: list[float] = []
        times_b: list[float] = []
        for _ in range(groups):
            for fn, bucket in ((fn_a, times_a), (fn_b, times_b)):
                grp: list[float] = []
                for _ in range(group_size + 1):
                    flush.zero_()
                    if use_sleep:
                        torch.cuda._sleep(sleep_cy)
                    s.record(stream)
                    fn()
                    e.record(stream)
                    e.synchronize()
                    grp.append(s.elapsed_time(e) * 1000.0)
                bucket.extend(grp[1:])
    torch.cuda.current_stream().wait_stream(stream)
    return sum(times_a) / len(times_a), sum(times_b) / len(times_b)


def bench_kineto_cold(fn, num_tests: int = 20, flush_mb: int = 256) -> tuple[float, list[tuple[str, float, int]]]:
    """Cold-L2 CUPTI/Kineto pure device kernel sum (us) excluding L2 flush & sleep."""
    flush = torch.empty(flush_mb * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    sleep_cy = _sleep_cycles(500.0)
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(num_tests):
            flush.zero_()
            torch.cuda._sleep(sleep_cy)
            fn()
        torch.cuda.synchronize()
    breakdown = []
    total_us = 0.0
    for evt in sorted(prof.key_averages(), key=lambda e: -(getattr(e, "device_time_total", 0) or 0)):
        t = getattr(evt, "device_time_total", 0) or 0
        kl = evt.key.lower()
        if t > 0 and "memset" not in kl and "sleep" not in kl and "spin_kernel" not in kl:
            per_call = t / num_tests
            total_us += per_call
            breakdown.append((evt.key, per_call, evt.count))
    return total_us, breakdown


def run_benchmarks():
    print("\n=== 5. Cold-L2 AAAA BBBB Benchmarks & Real SOL% (T=8192, M=4, D=256) ===")
    T, M, D = 8192, 4, 256
    K, N = M * D, (2 + M) * M
    x0, pm0, fn0, sc0, ba0, gy, gp, gpo, gc = make_inputs(T, M, D, seed=42)

    # 5a) Sinkhorn fwd & bwd
    comb_pre = torch.randn((T, 4, 4), device="cuda", dtype=torch.float32)
    comb_out = torch.empty_like(comb_pre)
    d_comb = torch.randn((T, 4, 4), device="cuda", dtype=torch.float32)
    d_comb_pre = torch.empty_like(comb_pre)

    sk_fwd_tk_ev, sk_fwd_opt_ev = bench_aaaa_bbbb_events(
        lambda: mhc_sinkhorn_fwd(comb_pre, comb_out, 20, 1e-6),
        lambda: sinkhorn_fwd(comb_pre, 20, 1e-6, out=comb_out),
    )
    sk_bwd_tk_ev, sk_bwd_opt_ev = bench_aaaa_bbbb_events(
        lambda: mhc_sinkhorn_bwd(d_comb, comb_pre, d_comb_pre, 20, 1e-6),
        lambda: sinkhorn_bwd(d_comb, comb_pre, 20, 1e-6, out=d_comb_pre),
    )
    sk_fwd_tk_k, _ = bench_kineto_cold(lambda: mhc_sinkhorn_fwd(comb_pre, comb_out, 20, 1e-6))
    sk_fwd_opt_k, _ = bench_kineto_cold(lambda: sinkhorn_fwd(comb_pre, 20, 1e-6, out=comb_out))
    sk_bwd_tk_k, _ = bench_kineto_cold(lambda: mhc_sinkhorn_bwd(d_comb, comb_pre, d_comb_pre, 20, 1e-6))
    sk_bwd_opt_k, _ = bench_kineto_cold(lambda: sinkhorn_bwd(d_comb, comb_pre, 20, 1e-6, out=d_comb_pre))

    # Sinkhorn SOL: fwd reads 524KB + writes 524KB = 1.0486MB; bwd reads 2*524KB + writes 524KB = 1.5729MB
    t_sol_sk_fwd = (2 * T * 16 * 4) / (PEAK_BW_GBS * 1e3)
    t_sol_sk_bwd = (3 * T * 16 * 4) / (PEAK_BW_GBS * 1e3)
    print(
        f"  sinkhorn_fwd: TK={sk_fwd_tk_k:.2f}us (ev={sk_fwd_tk_ev:.2f}us) -> "
        f"Opt={sk_fwd_opt_k:.2f}us (ev={sk_fwd_opt_ev:.2f}us)  "
        f"speedup={sk_fwd_tk_k / sk_fwd_opt_k:.2f}x  T_SOL={t_sol_sk_fwd:.2f}us  SOL={t_sol_sk_fwd / sk_fwd_opt_k * 100:.1f}%"
    )
    print(
        f"  sinkhorn_bwd: TK={sk_bwd_tk_k:.2f}us (ev={sk_bwd_tk_ev:.2f}us) -> "
        f"Opt={sk_bwd_opt_k:.2f}us (ev={sk_bwd_opt_ev:.2f}us)  "
        f"speedup={sk_bwd_tk_k / sk_bwd_opt_k:.2f}x  T_SOL={t_sol_sk_bwd:.2f}us  SOL={t_sol_sk_bwd / sk_bwd_opt_k * 100:.1f}%"
    )

    # 5b) Standalone hcpre_dx_apply_bwd & hcpre_dfn_bwd
    dom = torch.randn((T, N), device="cuda", dtype=torch.float32) * 0.1
    dss = torch.randn((T,), device="cuda", dtype=torch.float32) * 1e-3
    dx_apply_k, _ = bench_kineto_cold(lambda: hcpre_dx_apply_bwd(x0, gy, dom, fn0, dss, pm0))
    dfn_k, _ = bench_kineto_cold(lambda: hcpre_dfn_bwd(dom, x0))
    # dx_apply bytes: x(16.78MB)+gy(4.19MB)+dom(0.79MB)+fn(0.10MB)+dss(0.03MB)+pm(0.13MB)+xg(16.78MB)+gpm(0.13MB) = 38.93MB
    dx_apply_bytes = 2 * T * K * 2 + T * D * 2 + T * N * 4 + N * K * 4 + T * 4 + 2 * T * M * 4
    t_sol_dx_apply = dx_apply_bytes / (PEAK_BW_GBS * 1e3)
    # dfn bytes: x(16.78MB)+dom(0.79MB)+dfn(0.10MB) = 17.66MB (read-dominated -> 736.7 GB/s)
    dfn_bytes = T * K * 2 + T * N * 4 + N * K * 4
    t_sol_dfn = dfn_bytes / (PEAK_READ_GBS * 1e3)
    print(
        f"  hcpre_dx_apply_bwd: {dx_apply_k:.2f}us  W_min={dx_apply_bytes / 1e6:.2f}MB  "
        f"T_SOL={t_sol_dx_apply:.2f}us  SOL={t_sol_dx_apply / dx_apply_k * 100:.1f}%"
    )
    print(
        f"  hcpre_dfn_bwd     : {dfn_k:.2f}us  W_min={dfn_bytes / 1e6:.2f}MB  "
        f"T_SOL={t_sol_dfn:.2f}us  SOL={t_sol_dfn / dfn_k * 100:.1f}%"
    )

    # 5c) Full HcPre FWD & BWD: HcPreTileDeepGEMM vs HcPreTileDeepGEMMOpt (AAAA BBBB cold-L2)
    def make_bwd_runner(cls):
        x = x0.clone().detach().requires_grad_(True)
        pm = pm0.clone().detach().requires_grad_(True)
        fn = fn0.clone().detach().requires_grad_(True)
        sc = sc0.clone().detach().requires_grad_(True)
        ba = ba0.clone().detach().requires_grad_(True)
        outs = cls.apply(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6)

        def _bwd():
            x.grad = pm.grad = fn.grad = sc.grad = ba.grad = None
            torch.autograd.backward(outs, (gy, gp, gpo, gc), retain_graph=True)

        return _bwd

    def make_fwd_runner(cls):
        def _fwd():
            with torch.no_grad():
                return cls.apply(x0, pm0, fn0, sc0, ba0, M, 20, 1e-6, 1e-6)
        return _fwd

    # Capture CUDA graphs for zero-host-overhead AAAA BBBB device-span measurement
    def capture_fwd_graph(cls):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                with torch.no_grad():
                    cls.apply(x0, pm0, fn0, sc0, ba0, M, 20, 1e-6, 1e-6)
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=st):
            with torch.no_grad():
                cls.apply(x0, pm0, fn0, sc0, ba0, M, 20, 1e-6, 1e-6)
        torch.cuda.synchronize()
        return cg

    def capture_bwd_graph(cls):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        x = x0.clone().detach().requires_grad_(True)
        pm = pm0.clone().detach().requires_grad_(True)
        fn = fn0.clone().detach().requires_grad_(True)
        sc = sc0.clone().detach().requires_grad_(True)
        ba = ba0.clone().detach().requires_grad_(True)
        with torch.cuda.stream(st):
            outs = cls.apply(x, pm, fn, sc, ba, M, 20, 1e-6, 1e-6)
            for _ in range(3):
                x.grad = pm.grad = fn.grad = sc.grad = ba.grad = None
                torch.autograd.backward(outs, (gy, gp, gpo, gc), retain_graph=True)
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=st):
            x.grad = pm.grad = fn.grad = sc.grad = ba.grad = None
            torch.autograd.backward(outs, (gy, gp, gpo, gc), retain_graph=True)
        torch.cuda.synchronize()
        return cg, (x, pm, fn, sc, ba, outs)

    fwd_dg = make_fwd_runner(HcPreTileDeepGEMM)
    fwd_opt = make_fwd_runner(HcPreTileDeepGEMMOpt)
    bwd_dg = make_bwd_runner(HcPreTileDeepGEMM)
    bwd_opt = make_bwd_runner(HcPreTileDeepGEMMOpt)

    cg_fwd_dg = capture_fwd_graph(HcPreTileDeepGEMM)
    cg_fwd_opt = capture_fwd_graph(HcPreTileDeepGEMMOpt)
    cg_bwd_dg, _keep_dg = capture_bwd_graph(HcPreTileDeepGEMM)
    cg_bwd_opt, _keep_opt = capture_bwd_graph(HcPreTileDeepGEMMOpt)

    fwd_dg_cg, fwd_opt_cg = bench_aaaa_bbbb_events(cg_fwd_dg.replay, cg_fwd_opt.replay)
    bwd_dg_cg, bwd_opt_cg = bench_aaaa_bbbb_events(cg_bwd_dg.replay, cg_bwd_opt.replay)
    bwd_dg_eager, bwd_opt_eager = bench_aaaa_bbbb_events(bwd_dg, bwd_opt)

    fwd_dg_k, _ = bench_kineto_cold(fwd_dg)
    fwd_opt_k, fwd_opt_bd = bench_kineto_cold(fwd_opt)
    bwd_dg_k, _ = bench_kineto_cold(bwd_dg)
    bwd_opt_k, bwd_opt_bd = bench_kineto_cold(bwd_opt)

    # True W_min for full FWD & full BWD:
    # FWD: R(x=16.78MB, pm=0.13MB, fn=0.10MB) + W(y=4.19MB, pre=0.13MB, post=0.13MB, comb=0.52MB, out_mul=0.79MB, sqrsum=0.03MB) = 22.81MB
    fwd_min_bytes = T * K * 2 + T * M * 4 + N * K * 4 + T * D * 2 + 2 * T * M * 4 + T * M * M * 4 + T * N * 4 + T * 4
    t_sol_fwd = fwd_min_bytes / (PEAK_BW_GBS * 1e3)
    # BWD: R(x=16.78MB, gy=4.19MB, pm=0.13MB, fn=0.10MB, out_mul=0.79MB, sqrsum=0.03MB, gp=0.13MB, gpo=0.13MB, gc=0.52MB)
    #    + W(xg=16.78MB, gpm=0.13MB, dfn=0.10MB, dsc+dba~0) = 39.81MB
    bwd_min_bytes = (
        2 * T * K * 2
        + T * D * 2
        + 4 * T * M * 4
        + 2 * N * K * 4
        + T * N * 4
        + T * 4
        + T * M * M * 4
    )
    t_sol_bwd = bwd_min_bytes / (PEAK_BW_GBS * 1e3)

    print(
        f"  FWD full: DG={fwd_dg_cg:.2f}us (kineto={fwd_dg_k:.2f}us) -> "
        f"Opt={fwd_opt_cg:.2f}us (kineto={fwd_opt_k:.2f}us)  "
        f"speedup={fwd_dg_cg / fwd_opt_cg:.2f}x  T_SOL={t_sol_fwd:.2f}us  "
        f"SOL(CG)={t_sol_fwd / fwd_opt_cg * 100:.1f}%  SOL(kineto)={t_sol_fwd / fwd_opt_k * 100:.1f}%"
    )
    print(
        f"  BWD full: DG={bwd_dg_cg:.2f}us (kineto={bwd_dg_k:.2f}us, eager={bwd_dg_eager:.2f}us) -> "
        f"Opt={bwd_opt_cg:.2f}us (kineto={bwd_opt_k:.2f}us, eager={bwd_opt_eager:.2f}us)  "
        f"speedup={bwd_dg_cg / bwd_opt_cg:.2f}x  T_SOL={t_sol_bwd:.2f}us  "
        f"SOL(CG)={t_sol_bwd / bwd_opt_cg * 100:.1f}%  SOL(kineto)={t_sol_bwd / bwd_opt_k * 100:.1f}%"
    )
    print(
        f"  80-call step impact (CG cold-L2): "
        f"BWD {bwd_dg_cg * 80 / 1000:.2f}ms -> {bwd_opt_cg * 80 / 1000:.2f}ms (save {(bwd_dg_cg - bwd_opt_cg) * 80 / 1000:.2f}ms), "
        f"FWD+BWD {(fwd_dg_cg + bwd_dg_cg) * 80 / 1000:.2f}ms -> {(fwd_opt_cg + bwd_opt_cg) * 80 / 1000:.2f}ms "
        f"(save {(fwd_dg_cg + bwd_dg_cg - fwd_opt_cg - bwd_opt_cg) * 80 / 1000:.2f}ms)"
    )

    print("  [Kineto breakdown: Opt FWD]")
    for k, us, cnt in fwd_opt_bd:
        print(f"    {cnt:3d}x  {us:6.2f} us/call  {k[:85]}")
    print("  [Kineto breakdown: Opt BWD]")
    for k, us, cnt in bwd_opt_bd:
        print(f"    {cnt:3d}x  {us:6.2f} us/call  {k[:85]}")


def main():
    props = torch.cuda.get_device_properties(0)
    print(
        f"[env] {props.name} SMs={props.multi_processor_count} "
        f"L2={props.L2_cache_size // 1024 // 1024}MiB torch={torch.__version__} triton={triton.__version__}"
    )
    test_sinkhorn_unit()
    test_standalone_bwd_kernels()
    test_full_accuracy()
    test_cudagraph_and_repeatability()
    run_benchmarks()
    print("\nALL TESTS AND BENCHMARKS PASSED")


if __name__ == "__main__":
    main()

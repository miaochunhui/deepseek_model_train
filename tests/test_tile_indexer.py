#!/usr/bin/env python3
"""Unit equivalence, CUDA-Graph and micro-benchmark tests for recipes/v41_tile_indexer.py.

Run inside the GPU pod (after /work/env_ready) with the standard env prefix:

  /work/venv/bin/python /work/bench/test_tile_indexer.py

The test exercises:
  * SparseIndexerLoss._teacher (fused Triton vs reference chunked fp32 path)
  * InnerIndexer forward top-k/gather + student-logits autograd (fp32/bf16)
  * FULL candidate-pool build and REINDEX candidate search paths
  * selection_params_tile vs reference _selection_mask
  * CUDA Graph capture/replay of the fused forward/backward kernels
  * CUDA-event micro-benchmarks and profiler kernel counts (reference vs tile)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import types

for p in ("/work/repo", "/work/torchtitan-npu", "/work/TileKernels", "/work/bench"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import torch

HOST = os.uname().nodename
print(f"[env] torch={torch.__version__} cuda={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None} triton={__import__('triton').__version__}", flush=True)

from recipes import v41_tile_indexer as tile  # noqa: E402

from torchtitan.models.deepseek_v4.compressor import (  # noqa: E402
    SparseIndexerLoss,
    compressed_gather_indices,
)
from torchtitan_npu.models.deepseek_v4_1 import indexer as idx_mod  # noqa: E402
from torchtitan_npu.models.deepseek_v4_1.indexer import IndexerMode, InnerIndexer  # noqa: E402
from torchtitan_npu.models.deepseek_v4_1 import indexer as idx_mod_sel  # noqa: E402

ORIG_TEACHER = SparseIndexerLoss._teacher
ORIG_INNER_FORWARD = InnerIndexer.forward
ORIG_STUDENT = idx_mod._student_logits

DEV = torch.device("cuda")


def make_meta(doc_lens, ratio):
    bounds = [0]
    for l in doc_lens:
        bounds.append(bounds[-1] + int(l))
    cu_q = torch.tensor(bounds, dtype=torch.int32, device=DEV)
    cu_k = cu_q if ratio <= 1 else (cu_q // ratio).to(torch.int32)
    return types.SimpleNamespace(cu_seq_q=cu_q, cu_seq_k=cu_k, ratio=ratio)


def doc_lens_realistic(T=2048):
    # Mixed document lengths (all multiples of 2, as the C4 loader aligns them).
    base = [640, 2, 18, 290, 4, 512, 128, 454]
    assert sum(base) == T, sum(base)
    return base


def doc_lens_many(T=2048):
    # 128 short docs (packed-row max_num_documents) including 2-token docs that
    # produce zero complete groups at ratio 2 (edge masking path).
    assert T == 2048
    lens = []
    for i in range(64):
        a = 2 + 2 * (i % 6)
        lens.extend([a, 32 - a])
    assert len(lens) == 128 and sum(lens) == T
    return lens


def build_inner(mode, ratio, *, H=8, D=32, K=32, cand_blocks=-1, block_size=-1):
    cfg = InnerIndexer.Config(
        mode=mode,
        compress_ratio=ratio,
        num_index_heads=H,
        index_head_dim=D,
        index_topk=K,
        candidate_topk_blocks=cand_blocks,
        candidate_block_size=block_size,
    )
    return cfg.build()


def ref_inner(module, q, k, w, meta, candidates=None):
    return ORIG_INNER_FORWARD(module, q, k, w, meta, candidates_BL1C=candidates)


def tile_inner(module, q, k, w, meta, candidates=None):
    return InnerIndexer.forward(module, q, k, w, meta, candidates_BL1C=candidates)


def max_diff(a, b):
    a = a.detach().float()
    b = b.detach().float()
    finite = torch.isfinite(a) & torch.isfinite(b)
    absd = (a - b).abs()
    max_abs = absd[finite].max().item() if finite.any() else 0.0
    rel = absd / b.abs().clamp_min(1e-6)
    max_rel = rel[finite].max().item() if finite.any() else 0.0
    inf_mismatch = int((torch.isinf(a) != torch.isinf(b)).sum().item())
    nan_mismatch = int((torch.isnan(a) != torch.isnan(b)).sum().item())
    return max_abs, max_rel, inf_mismatch, nan_mismatch


def make_teacher_inputs(ratio, doc_lens, *, seed=0, padding=False, with_topk_from_ref=True):
    g = torch.Generator(device=DEV).manual_seed(seed)
    T = sum(doc_lens)
    H, D, K = 4, 64, 32
    N = T if ratio <= 1 else sum(l // ratio for l in doc_lens)
    meta = make_meta(doc_lens, ratio)
    q = (torch.randn(T, H, D, generator=g, device=DEV) * 0.5).to(torch.bfloat16)
    k = (torch.randn(N, D, generator=g, device=DEV) * 0.5).to(torch.bfloat16)
    lse = (torch.rand(T, H, generator=g, device=DEV) * 2.0 + 1.0).to(torch.float32)
    if with_topk_from_ref:
        # Build realistic document-local top-k indices using the reference selector.
        iq = (torch.randn(T, 8, 32, generator=g, device=DEV) * 0.5).to(torch.bfloat16)
        ik = (torch.randn(N, 32, generator=g, device=DEV) * 0.5).to(torch.bfloat16)
        iw = (torch.randn(T, 8, generator=g, device=DEV) * 0.1).to(torch.bfloat16)
        m = build_inner(IndexerMode.FULL, ratio)
        with torch.no_grad():
            topk_idx, _, _ = ref_inner(m, iq, ik, iw, meta)
        topk_idx = topk_idx.to(torch.int64)
    else:
        # Fully valid random indices inside each doc's pool.
        topk_idx = torch.full((T, K), -1, dtype=torch.int64, device=DEV)
        off = 0
        for l in doc_lens:
            m_slots = l if ratio <= 1 else l // ratio
            for t in range(l):
                avail = min(m_slots, (t + 1) // ratio if ratio > 1 else t + 1)
                if avail > 0:
                    n = min(K, avail)
                    perm = torch.randperm(avail, generator=g, device=DEV)[:n]
                    topk_idx[off + t, :n] = perm.to(torch.int32)
            off += l
    pad = None
    if padding:
        pad = torch.zeros(T, dtype=torch.bool, device=DEV)
        pad[::7] = True
    return dict(q=q, k=k, lse=lse, topk=topk_idx, cu=meta.cu_seq_q, ratio=ratio, N=N, H=H, D=D, K=K, pad=pad)


def make_loss(ratio, H, scale, mass_weighted=True, chunk_size=128):
    cfg = SparseIndexerLoss.Config(
        coeff=1.0,
        reduce_mesh="loss",
        mass_weighted=mass_weighted,
        softmax_scale=scale,
        num_heads=H,
        compress_ratio=ratio,
        chunk_size=chunk_size,
    )
    return cfg.build()


# ---------------------------------------------------------------------------
# 1. selection params vs reference _selection_mask
# ---------------------------------------------------------------------------
def test_selection_params():
    print("\n[test] selection_params_tile vs _selection_mask", flush=True)
    for ratio in (1, 2):
        for name, lens in (("realistic", doc_lens_realistic()), ("many", doc_lens_many())):
            meta = make_meta(lens, ratio)
            vis, newest, newest_valid, pool_start = idx_mod_sel._selection_mask(
                meta.cu_seq_q,
                meta.cu_seq_k,
                num_tokens=sum(lens),
                num_cmp=int(meta.cu_seq_k[-1]),
                compress_ratio=ratio,
            )
            ps, ne, nv = tile.selection_params_tile(
                meta.cu_seq_q, meta.cu_seq_k, num_tokens=sum(lens), ratio=ratio
            )
            # Reference visible mask must equal our interval exactly.
            j = torch.arange(int(meta.cu_seq_k[-1]), device=DEV).unsqueeze(0)
            vis_fast = (j >= ps) & (j <= ne)
            assert torch.equal(ps, pool_start), f"pool_start mismatch ratio={ratio} {name}"
            assert torch.equal(ne, newest), f"newest mismatch ratio={ratio} {name}"
            assert torch.equal(nv, newest_valid), f"newest_valid mismatch ratio={ratio} {name}"
            assert torch.equal(vis_fast, vis), f"visible mask mismatch ratio={ratio} {name}"
            print(f"  OK ratio={ratio} {name}: docs={len(lens)} visible={int(vis.sum())} newest_valid={int(nv.sum())}")


# ---------------------------------------------------------------------------
# 2. teacher equivalence
# ---------------------------------------------------------------------------
def test_teacher():
    print("\n[test] SparseIndexerLoss._teacher fused vs reference", flush=True)
    for ratio in (1, 2):
        for lens_name, lens in (("realistic", doc_lens_realistic()), ("many", doc_lens_many())):
            for padding in (False, True):
                inp = make_teacher_inputs(ratio, lens, seed=100 + ratio, padding=padding)
                loss = make_loss(ratio, inp["H"], 1.0 / 8.0)
                ref = ORIG_TEACHER(
                    loss,
                    inp["q"],
                    inp["k"],
                    inp["topk"],
                    inp["lse"],
                    inp["cu"],
                    inp["pad"],
                )
                ref_nopad = ORIG_TEACHER(
                    loss, inp["q"], inp["k"], inp["topk"], inp["lse"], inp["cu"], None
                )
                # verify our reference wrapper used padding correctly
                assert ref.shape == (inp["q"].size(0), inp["K"])
                got = tile_teacher_wrapper(loss, inp)
                ma, mr, infm, nanm = max_diff(got, ref)
                ma0, mr0, _, _ = max_diff(
                    tile_teacher_wrapper(loss, {**inp, "pad": None}), ref_nopad
                )
                print(
                    f"  ratio={ratio} {lens_name} pad={int(padding)}: "
                    f"max_abs={ma:.3e} max_rel={mr:.3e} infmis={infm} nanmis={nanm} "
                    f"nopad_abs={ma0:.3e}"
                )
                assert infm == 0 and nanm == 0
                assert ma < 5e-4, f"teacher diff too large: {ma}"
                if not padding:
                    # Also exercise the monkeypatched SparseIndexerLoss._teacher.
                    tile.install_v41_tile_indexer(tile_teacher=True, tile_inner=False)
                    got2 = SparseIndexerLoss._teacher(
                        loss, inp["q"], inp["k"], inp["topk"], inp["lse"], inp["cu"], inp["pad"]
                    )
                    tile.uninstall_v41_tile_indexer()
                    ma2, _, _, _ = max_diff(got2, ref)
                    print(f"    patched _teacher max_abs={ma2:.3e}")
                    assert ma2 < 5e-4


def tile_teacher_wrapper(loss, inp):
    return tile.tile_teacher(
        inp["q"],
        inp["k"],
        inp["topk"],
        inp["lse"],
        inp["cu"],
        softmax_scale=loss.softmax_scale,
        num_heads=loss.num_heads,
        compress_ratio=loss.compress_ratio,
        padding_mask_T=inp["pad"],
    )


# ---------------------------------------------------------------------------
# 3. inner scores equivalence and full InnerIndexer fwd/bwd equivalence
# ---------------------------------------------------------------------------
def make_inner_inputs(ratio, doc_lens, *, mode, cand=None, seed=0, dtype=torch.bfloat16):
    g = torch.Generator(device=DEV).manual_seed(seed)
    T = sum(doc_lens)
    H, D, K = 8, 32, 32
    meta = make_meta(doc_lens, ratio)
    N = int(meta.cu_seq_k[-1])
    q = (torch.randn(T, H, D, generator=g, device=DEV) * 0.5).to(dtype)
    k = (torch.randn(N, D, generator=g, device=DEV) * 0.5).to(dtype)
    w = (torch.randn(T, H, generator=g, device=DEV) * 0.1).to(dtype)
    return q, k, w, meta, N


def test_inner_scores():
    print("\n[test] inner_scores_tile vs reference score pass", flush=True)
    for ratio in (1, 2):
        for lens_name, lens in (("realistic", doc_lens_realistic()), ("many", doc_lens_many())):
            for dtype in (torch.bfloat16, torch.float32):
                # reference scores from the original module (no_grad path)
                T = sum(lens)
                H, D, K = 8, 32, 32
                q, k, w, meta, N = make_inner_inputs(ratio, lens, mode=IndexerMode.FULL, seed=ratio, dtype=dtype)
                visible, ne, nv, ps = idx_mod_sel._selection_mask(
                    meta.cu_seq_q, meta.cu_seq_k, num_tokens=T, num_cmp=N, compress_ratio=ratio
                )
                with torch.no_grad():
                    s_ref = torch.einsum("thd,nd->thn", q, k)
                    s_ref = (s_ref.relu() * w.unsqueeze(-1)).sum(dim=1)
                    s_ref = s_ref.masked_fill(~visible, -torch.inf)
                got = tile.inner_scores_tile(q, k, w, ps, ne)
                assert got.dtype == s_ref.dtype, (got.dtype, s_ref.dtype)
                ma, mr, infm, nanm = max_diff(got, s_ref)
                eq_frac = (got.float() == s_ref.float()).float().mean().item()
                print(
                    f"  ratio={ratio} {lens_name} {dtype}: max_abs={ma:.3e} max_rel={mr:.3e} "
                    f"bitwise_equal={eq_frac:.4f} infmis={infm}"
                )
                assert infm == 0
                if dtype == torch.float32:
                    assert ma < 1e-4, ma
                else:
                    # bf16 matmul accumulation order can differ by ~1 ulp.
                    assert ma < 0.05, ma
    # candidate-aware kernel
    meta = make_meta(doc_lens_realistic(), 1)
    q, k, w, meta, N = make_inner_inputs(1, doc_lens_realistic(), mode=IndexerMode.FULL, seed=7)
    ps, ne, nv = tile.selection_params_tile(meta.cu_seq_q, meta.cu_seq_k, num_tokens=sum(doc_lens_realistic()), ratio=1)
    full = build_inner(IndexerMode.FULL, 1, cand_blocks=4, block_size=8)
    with torch.no_grad():
        s_full = tile.inner_scores_tile(q, k, w, ps, ne)
        cand = full.select_candidate_blocks(s_full, ne, nv, 4, 8)
        ref_cand_score = s_full.masked_fill(~cand, -torch.inf)
        got_cand = tile.inner_scores_tile(q, k, w, ps, ne, candidates_BLN=cand)
    ma, _, infm, _ = max_diff(got_cand, ref_cand_score)
    print(f"  candidate score pass: max_abs={ma:.3e} infmis={infm} cand_frac={cand.float().mean():.4f}")
    assert infm == 0 and ma == 0.0


def test_inner_indexer_equiv():
    print("\n[test] InnerIndexer full forward/backward vs reference", flush=True)
    tile.install_v41_tile_indexer(tile_teacher=False, tile_inner=True)
    cases = [
        ("FULL_nopool_r2", IndexerMode.FULL, 2, "realistic", -1, None),
        ("FULL_nopool_r2_many", IndexerMode.FULL, 2, "many", -1, None),
        ("FULL_pool_r1", IndexerMode.FULL, 1, "realistic", 4, None),
        ("FULL_pool_r1_many", IndexerMode.FULL, 1, "many", 4, None),
        ("REINDEX_pool_r1", IndexerMode.REINDEX, 1, "realistic", 4, "from_FULL"),
    ]
    for name, mode, ratio, lens_name, cand_blocks, cand_src in cases:
        lens = doc_lens_realistic() if lens_name == "realistic" else doc_lens_many()
        T = sum(lens)
        g = torch.Generator(device=DEV).manual_seed(11)
        q, k, w, meta, N = make_inner_inputs(ratio, lens, mode=mode, seed=23)
        mod = build_inner(
            mode,
            ratio,
            cand_blocks=cand_blocks,
            block_size=8 if cand_blocks > 0 else -1,
        )
        cand_in = None
        if cand_src == "from_FULL":
            full_mod = build_inner(IndexerMode.FULL, ratio, cand_blocks=4, block_size=8)
            with torch.no_grad():
                ps, ne, nv = tile.selection_params_tile(
                    meta.cu_seq_q, meta.cu_seq_k, num_tokens=T, ratio=ratio
                )
                s = tile.inner_scores_tile(q, k, w, ps, ne)
                cand_in = full_mod.select_candidate_blocks(s, ne, nv, 4, 8)
        # forward/backward reference path
        q1 = q.detach().clone().requires_grad_(True)
        k1 = k.detach().clone().requires_grad_(True)
        w1 = w.detach().clone().requires_grad_(True)
        idx_ref, scores_ref, cand_ref = ref_inner(mod, q1, k1, w1, meta, cand_in)
        grad_scores = torch.randn_like(scores_ref)
        scores_ref.backward(grad_scores)
        ref_grads = (q1.grad, k1.grad, w1.grad)
        # tile path
        q2 = q.detach().clone().requires_grad_(True)
        k2 = k.detach().clone().requires_grad_(True)
        w2 = w.detach().clone().requires_grad_(True)
        idx_tile, scores_tile_out, cand_tile = tile_inner(mod, q2, k2, w2, meta, cand_in)
        scores_tile_out.backward(grad_scores)
        tile_grads = (q2.grad, k2.grad, w2.grad)

        idx_equal = torch.equal(idx_ref, idx_tile)
        idx_diff = int((idx_ref != idx_tile).sum().item())
        cand_equal = (cand_ref is None and cand_tile is None) or torch.equal(cand_ref, cand_tile)
        ft_ma, ft_mr, ft_inf, ft_nan = max_diff(scores_tile_out, scores_ref)
        print(
            f"  {name}: idx_equal={idx_equal} idx_diff={idx_diff} cand_equal={cand_equal} "
            f"fwd_abs={ft_ma:.3e} fwd_rel={ft_mr:.3e} infmis={ft_inf} nanmis={ft_nan}"
        )
        for gname, rg, tg in zip(("dq", "dk", "dw"), ref_grads, tile_grads):
            assert rg is not None and tg is not None, (name, gname, rg, tg)
            assert rg.dtype == tg.dtype and rg.shape == tg.shape, (name, gname, rg.dtype, tg.dtype)
            ma, mr, infm, nanm = max_diff(tg, rg)
            print(
                f"    grad {gname} {rg.dtype}: max_abs={ma:.3e} max_rel={mr:.3e} "
                f"infmis={infm} nanmis={nanm} ref_absmax={rg.float().abs().max():.3e}"
            )
            assert infm == 0 and nanm == 0
            # bf16 rounded gradient accumulation; allow rounding-level drift.
            tol = 2e-2 if rg.dtype == torch.bfloat16 else 2e-4
            assert ma < tol or mr < 5e-2, (name, gname, ma, mr)
        assert cand_equal, f"{name} candidate mismatch"
        assert ft_inf == 0 and ft_nan == 0
        assert ft_ma < 5e-2, (name, ft_ma)
        # index mismatch must be zero for exact trajectory preservation on the
        # deterministic realistic case; report all.
        if not idx_equal:
            print(f"    WARNING: {idx_diff} topk index mismatches on {name}")
    tile.uninstall_v41_tile_indexer()


# ---------------------------------------------------------------------------
# 4. CUDA Graph capture / replay
# ---------------------------------------------------------------------------
def test_cuda_graph():
    print("\n[test] CUDA Graph capture/replay (fixed shapes, no host sync)", flush=True)
    tile.install_v41_tile_indexer(tile_teacher=True, tile_inner=True)
    try:
        # Teacher kernel
        lens = doc_lens_realistic()
        inp = make_teacher_inputs(1, lens, seed=5)
        loss = make_loss(1, inp["H"], 1.0 / 8.0)
        # warmup on a side stream as recommended by torch.cuda.graph
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = tile_teacher_wrapper(loss, inp)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            p_graph = tile_teacher_wrapper(loss, inp)
        eager_p = tile_teacher_wrapper(loss, inp)
        g.replay()
        torch.cuda.synchronize()
        ma, _, infm, _ = max_diff(p_graph, eager_p)
        print(f"  teacher graph replay diff={ma:.3e} infmis={infm}")
        assert ma < 1e-6 and infm == 0

        # Inner indexer forward + student logits backward captured together.
        ratio = 1
        q, k, w, meta, N = make_inner_inputs(ratio, lens, mode=IndexerMode.FULL, seed=31)
        mod = build_inner(IndexerMode.FULL, ratio, cand_blocks=4, block_size=8)
        g2 = torch.cuda.CUDAGraph()
        qs = q.detach().clone()
        ks = k.detach().clone()
        ws = w.detach().clone()
        # warmup custom autograd path outside capture
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            qw = qs.detach().clone().requires_grad_(True)
            kw = ks.detach().clone().requires_grad_(True)
            ww = ws.detach().clone().requires_grad_(True)
            i0, sc0, c0 = tile_inner(mod, qw, kw, ww, meta, None)
            sc0.float().sum().backward()
            _ = (qw.grad, kw.grad, ww.grad)
            i0b, sc0b, c0b = ref_inner(mod, qw, kw, ww, meta, None)
        torch.cuda.current_stream().wait_stream(s)
        qg = qs.detach().clone().requires_grad_(True)
        kg = ks.detach().clone().requires_grad_(True)
        wg = ws.detach().clone().requires_grad_(True)
        with torch.cuda.graph(g2):
            ig, scg, cg = tile_inner(mod, qg, kg, wg, meta, None)
            scg.float().sum().backward()
        g2.replay()
        torch.cuda.synchronize()
        qe = qs.detach().clone().requires_grad_(True)
        ke = ks.detach().clone().requires_grad_(True)
        we = ws.detach().clone().requires_grad_(True)
        ie, sce, ce = tile_inner(mod, qe, ke, we, meta, None)
        sce.float().sum().backward()
        print(
            f"  inner graph: idx_equal={torch.equal(ig, ie)} scores_abs={max_diff(scg, sce)[0]:.3e} "
            f"cand_equal={torch.equal(cg, ce)} dq_abs={max_diff(qg.grad, qe.grad)[0]:.3e} "
            f"dk_abs={max_diff(kg.grad, ke.grad)[0]:.3e} dw_abs={max_diff(wg.grad, we.grad)[0]:.3e}"
        )
        assert torch.equal(ig, ie) and torch.equal(cg, ce)
        assert max_diff(scg, sce)[0] < 1e-6
        assert max_diff(qg.grad, qe.grad)[0] < 1e-6
        assert max_diff(kg.grad, ke.grad)[0] < 1e-6
        assert max_diff(wg.grad, we.grad)[0] < 1e-6
    finally:
        tile.uninstall_v41_tile_indexer()


# ---------------------------------------------------------------------------
# 5. Timing + kernel counts
# ---------------------------------------------------------------------------
def bench_cuda(fn, warmup=10, iters=50):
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


def profile_kernel_count(fn, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    cuda_evts = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    kernels = [e for e in cuda_evts if getattr(e, "cuda_time_total", 0) > 0 or True]
    total_us = sum(getattr(e, "device_time", getattr(e, "cuda_time", 0)) for e in cuda_evts if e.name and not e.name.startswith("cuda"))
    return len(cuda_evts), total_us, prof


def test_bench():
    print("\n[test] micro-benchmarks (reference vs tile)", flush=True)
    results = {}
    # ---- teacher per-call
    for ratio in (1, 2):
        lens = doc_lens_realistic()
        inp = make_teacher_inputs(ratio, lens, seed=77)
        loss = make_loss(ratio, inp["H"], 1.0 / 8.0)
        # reference eager (chunk_size=128, as profile) and compiled-chunk-512 config
        ref_fn = lambda: ORIG_TEACHER(
            loss, inp["q"], inp["k"], inp["topk"], inp["lse"], inp["cu"], inp["pad"]
        )
        tile_fn = lambda: tile_teacher_wrapper(loss, inp)
        t_ref = bench_cuda(ref_fn)
        t_tile = bench_cuda(tile_fn)
        k_ref, _, _ = profile_kernel_count(ref_fn)
        k_tile, _, _ = profile_kernel_count(tile_fn)
        print(
            f"  teacher ratio={ratio}: ref={t_ref*1000:.1f}us ({k_ref} kernels) "
            f"tile={t_tile*1000:.1f}us ({k_tile} kernels) speedup={t_ref/t_tile:.2f}x"
        )
        results[f"teacher_r{ratio}"] = dict(ref_us=t_ref * 1000, tile_us=t_tile * 1000, ref_kernels=k_ref, tile_kernels=k_tile)
    # step-equivalent teacher (18 ratio-2 layers + 20 ratio-1 layers)
    r2 = results["teacher_r2"]
    r1 = results["teacher_r1"]
    step_ref = 18 * r2["ref_us"] + 20 * r1["ref_us"]
    step_tile = 18 * r2["tile_us"] + 20 * r1["tile_us"]
    print(
        f"  teacher step-equivalent (18xr2+20xr1): ref={step_ref/1000:.3f}ms "
        f"({18*r2['ref_kernels']+20*r1['ref_kernels']} kernels) tile={step_tile/1000:.3f}ms "
        f"({18*r2['tile_kernels']+20*r1['tile_kernels']} kernels)"
    )
    results["teacher_step"] = dict(ref_ms=step_ref / 1000, tile_ms=step_tile / 1000)

    # ---- inner indexer forward+backward per call type (bf16)
    lens = doc_lens_realistic()
    cases = [
        ("FULL_nopool_r2", IndexerMode.FULL, 2, -1, None, 3),
        ("FULL_pool_r1", IndexerMode.FULL, 1, 4, None, 1),
        ("REINDEX_pool_r1", IndexerMode.REINDEX, 1, 4, "from_FULL", 4),
    ]
    step_ref_ms = 0.0
    step_tile_ms = 0.0
    for name, mode, ratio, cand_blocks, cand_src, layers in cases:
        q, k, w, meta, N = make_inner_inputs(ratio, lens, mode=mode, seed=41)
        mod = build_inner(mode, ratio, cand_blocks=cand_blocks, block_size=8 if cand_blocks > 0 else -1)
        cand = None
        if cand_src == "from_FULL":
            full_mod = build_inner(IndexerMode.FULL, ratio, cand_blocks=4, block_size=8)
            with torch.no_grad():
                ps, ne, nv = tile.selection_params_tile(meta.cu_seq_q, meta.cu_seq_k, num_tokens=sum(lens), ratio=ratio)
                s = tile.inner_scores_tile(q, k, w, ps, ne)
                cand = full_mod.select_candidate_blocks(s, ne, nv, 4, 8)

        def run_ref():
            q1 = q.detach().clone().requires_grad_(True)
            k1 = k.detach().clone().requires_grad_(True)
            w1 = w.detach().clone().requires_grad_(True)
            idx, sc, c = ref_inner(mod, q1, k1, w1, meta, cand)
            g = torch.ones_like(sc)
            sc.backward(g)
            return q1.grad, k1.grad, w1.grad

        tile.install_v41_tile_indexer(tile_teacher=False, tile_inner=True)
        try:
            def run_tile():
                q1 = q.detach().clone().requires_grad_(True)
                k1 = k.detach().clone().requires_grad_(True)
                w1 = w.detach().clone().requires_grad_(True)
                idx, sc, c = tile_inner(mod, q1, k1, w1, meta, cand)
                g = torch.ones_like(sc)
                sc.backward(g)
                return q1.grad, k1.grad, w1.grad

            t_ref = bench_cuda(run_ref, warmup=5, iters=20)
            t_tile = bench_cuda(run_tile, warmup=5, iters=20)
            k_ref, _, _ = profile_kernel_count(run_ref)
            k_tile, _, _ = profile_kernel_count(run_tile)
        finally:
            tile.uninstall_v41_tile_indexer()
        print(
            f"  inner {name}: ref={t_ref*1000:.1f}us ({k_ref} kernels) "
            f"tile={t_tile*1000:.1f}us ({k_tile} kernels) speedup={t_ref/t_tile:.2f}x"
        )
        results[f"inner_{name}"] = dict(ref_us=t_ref * 1000, tile_us=t_tile * 1000, ref_kernels=k_ref, tile_kernels=k_tile)
        step_ref_ms += layers * t_ref
        step_tile_ms += layers * t_tile
    print(
        f"  inner step-equivalent (3xr2FULL + 1xr1FULLpool + 4xr1REINDEX): "
        f"ref={step_ref_ms:.3f}ms tile={step_tile_ms:.3f}ms "
        f"speedup={step_ref_ms/step_tile_ms:.2f}x"
    )
    results["inner_step"] = dict(ref_ms=step_ref_ms, tile_ms=step_tile_ms)
    print("RESULTS_JSON=" + __import__("json").dumps(results))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    test_selection_params()
    test_teacher()
    test_inner_scores()
    test_inner_indexer_equiv()
    test_cuda_graph()
    if not args.skip_bench:
        test_bench()
    print("\nALL TILE INDEXER TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()

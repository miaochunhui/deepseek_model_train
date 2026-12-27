#!/usr/bin/env python3
"""Verification, CUDA-Graph, 30x repeatability, and cold-L2 AAAA BBBB SOL benchmark
for recipes/v41_tile_indexer_tc.py (SM120 Tensor-Core + fused register-resident Top-K).

Run inside the GPU pod under GPU lock:
  flock /work/gpu.lock -c '/work/venv/bin/python /work/bench/test_indexer_tc.py'
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import types

for p in ("/work/repo", "/work/torchtitan-npu", "/work/TileKernels", "/work/bench"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import torch
import triton

from recipes import v41_tile_indexer as v1_tile
from recipes import v41_tile_indexer_tc as tc
from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss
from torchtitan_npu.models.deepseek_v4_1 import indexer as idx_mod
from torchtitan_npu.models.deepseek_v4_1.indexer import IndexerMode, InnerIndexer

ORIG_TEACHER = SparseIndexerLoss._teacher
ORIG_INNER_FORWARD = InnerIndexer.forward
ORIG_STUDENT = idx_mod._student_logits

DEV = torch.device("cuda")

# RTX PRO 4500 Blackwell (SM120) measured baselines from dka_context.md
PEAK_BF16_TFLOPS_RATED = 202.0
PEAK_BF16_TFLOPS_SUSTAINED = 144.0
PEAK_GDDR7_RO_GBS = 736.7
PEAK_GDDR7_RW_GBS = 703.4


def _cuda_sleep_cycles(us: float) -> int:
    try:
        from cuda.bindings import runtime as cudart
        err, khz = cudart.cudaDeviceGetAttribute(
            cudart.cudaDeviceAttr.cudaDevAttrClockRate, int(torch.cuda.current_device())
        )
        if int(err) == 0 and khz > 0:
            return max(1, int(round(us * khz / 1000.0)))
    except Exception:
        pass
    return max(1, int(round(us * 2407.0)))


def make_meta(doc_lens, ratio, pad_docs_to=None):
    bounds = [0]
    for l in doc_lens:
        bounds.append(bounds[-1] + int(l))
    if pad_docs_to is not None:
        while len(bounds) < pad_docs_to + 1:
            bounds.append(bounds[-1])
    cu_q = torch.tensor(bounds, dtype=torch.int32, device=DEV)
    cu_k = cu_q if ratio <= 1 else (cu_q // ratio).to(torch.int32)
    return types.SimpleNamespace(cu_seq_q=cu_q, cu_seq_k=cu_k, ratio=ratio)


def doc_lens_realistic(T=8192):
    base = [640, 2, 18, 290, 4, 512, 128, 454]  # sum=2048
    assert T % 2048 == 0
    return base * (T // 2048)


def doc_lens_many(T=8192):
    # Mix of very short docs including 2-token docs (0 complete groups at ratio=2)
    lens = []
    for i in range(T // 32):
        a = 2 + 2 * (i % 6)
        lens.extend([a, 32 - a])
    assert sum(lens) == T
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


def make_inner_inputs(ratio, doc_lens, *, H=8, D=32, seed=0, dtype=torch.bfloat16, pad_docs_to=None):
    g = torch.Generator(device=DEV).manual_seed(seed)
    T = sum(doc_lens)
    meta = make_meta(doc_lens, ratio, pad_docs_to=pad_docs_to)
    N = int(meta.cu_seq_k[-1].item())
    q = (torch.randn(T, H, D, generator=g, device=DEV) * 0.5).to(dtype)
    k = (torch.randn(N, D, generator=g, device=DEV) * 0.5).to(dtype)
    w = (torch.randn(T, H, generator=g, device=DEV) * 0.1).to(dtype)
    return q, k, w, meta, N


def max_diff(a, b):
    a = a.detach().float()
    b = b.detach().float()
    finite = torch.isfinite(a) & torch.isfinite(b)
    absd = (a - b).abs()
    max_abs = absd[finite].max().item() if finite.any() else 0.0
    rel = absd / b.abs().clamp_min(1e-6)
    max_rel = rel[finite].max().item() if finite.any() else 0.0
    inf_m = int((torch.isinf(a) != torch.isinf(b)).sum().item())
    nan_m = int((torch.isnan(a) != torch.isnan(b)).sum().item())
    return max_abs, max_rel, inf_m, nan_m


def bench_cold_aaaa_bbbb(fn_a, fn_b, *, groups=4, per_group=10, warmup=5, flush_mb=256):
    """Cold-L2 AAAA BBBB alternating benchmark (discards first call of every group)."""
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    l2_bytes = getattr(props, "L2_cache_size", getattr(props, "l2_cache_size", 64 << 20))
    flush_elems = max(flush_mb << 20, 2 * l2_bytes) // 4
    flush = torch.ones(flush_elems, dtype=torch.int32, device=DEV)
    sleep_cycles = _cuda_sleep_cycles(300.0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn_a()
            fn_b()
        stream.synchronize()

        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        samples_a, samples_b = [], []
        for _ in range(groups):
            for i in range(per_group + 1):
                flush.sum()
                torch.cuda._sleep(sleep_cycles)
                s.record(stream)
                fn_a()
                e.record(stream)
                e.synchronize()
                if i > 0:
                    samples_a.append(s.elapsed_time(e) * 1000.0)
            for i in range(per_group + 1):
                flush.sum()
                torch.cuda._sleep(sleep_cycles)
                s.record(stream)
                fn_b()
                e.record(stream)
                e.synchronize()
                if i > 0:
                    samples_b.append(s.elapsed_time(e) * 1000.0)
    torch.cuda.current_stream().wait_stream(stream)
    samples_a.sort()
    samples_b.sort()
    mean_a = sum(samples_a) / len(samples_a)
    mean_b = sum(samples_b) / len(samples_b)
    med_a = samples_a[len(samples_a) // 2]
    med_b = samples_b[len(samples_b) // 2]
    return mean_a, med_a, mean_b, med_b


# ---------------------------------------------------------------------------
# 1. selection_params_tile equivalence (including padded max_num_documents=128)
# ---------------------------------------------------------------------------
def test_selection_params():
    print("\n[1] selection_params_tile vs _selection_mask", flush=True)
    for ratio in (1, 2):
        for name, lens, pad_d in (
            ("realistic_8192", doc_lens_realistic(8192), 128),
            ("many_8192", doc_lens_many(8192), None),
            ("single_8192", [8192], 128),
        ):
            meta = make_meta(lens, ratio, pad_docs_to=pad_d)
            T = sum(lens)
            N = int(meta.cu_seq_k[-1].item())
            vis, ne_r, nv_r, ps_r = idx_mod._selection_mask(
                meta.cu_seq_q, meta.cu_seq_k, num_tokens=T, num_cmp=N, compress_ratio=ratio
            )
            ps, ne, nv = tc.selection_params_tile(meta.cu_seq_q, meta.cu_seq_k, num_tokens=T, ratio=ratio)
            assert torch.equal(ps.to(ps_r.dtype), ps_r), f"ps mismatch {name} r={ratio}"
            assert torch.equal(ne.to(ne_r.dtype), ne_r), f"ne mismatch {name} r={ratio}"
            assert torch.equal(nv, nv_r), f"nv mismatch {name} r={ratio}"
            print(f"  OK ratio={ratio} {name}: T={T} N={N} visible={int(vis.sum())}", flush=True)


# ---------------------------------------------------------------------------
# 2. Exact equivalence on all 3 base40 modes @ T=8192 + edge shapes + round_bf16
# ---------------------------------------------------------------------------
def test_equivalence():
    print("\n[2] Exact numerical / topk-membership equivalence (T=8192, H=8, D=32, K=32 + edge shapes)", flush=True)
    tc.install_v41_tile_indexer_tc(tile_teacher=True, tile_inner=True)
    try:
        cases = [
            ("FULL_nopool_r2_single8192", IndexerMode.FULL, 2, [8192], -1, -1, 8, 32, 32, torch.bfloat16),
            ("FULL_nopool_r2_4x2048", IndexerMode.FULL, 2, [2048] * 4, -1, -1, 8, 32, 32, torch.bfloat16),
            ("FULL_nopool_r2_32docs", IndexerMode.FULL, 2, doc_lens_realistic(8192), -1, -1, 8, 32, 32, torch.bfloat16),
            ("FULL_nopool_r2_many", IndexerMode.FULL, 2, doc_lens_many(8192), -1, -1, 8, 32, 32, torch.bfloat16),
            ("FULL_pool_r1_single8192", IndexerMode.FULL, 1, [8192], 4, 8, 8, 32, 32, torch.bfloat16),
            ("FULL_pool_r1_4x2048", IndexerMode.FULL, 1, [2048] * 4, 4, 8, 8, 32, 32, torch.bfloat16),
            ("FULL_pool_r1_32docs", IndexerMode.FULL, 1, doc_lens_realistic(8192), 4, 8, 8, 32, 32, torch.bfloat16),
            ("FULL_pool_r1_many", IndexerMode.FULL, 1, doc_lens_many(8192), 4, 8, 8, 32, 32, torch.bfloat16),
            # Non-aligned T (not multiple of 16) + small N < K
            ("FULL_pool_r1_oddT1003", IndexerMode.FULL, 1, [333, 17, 653], 4, 8, 8, 32, 32, torch.bfloat16),
            ("FULL_nopool_r2_smallN20", IndexerMode.FULL, 2, [40], -1, -1, 8, 32, 32, torch.bfloat16),
            # General Triton fallback shapes (fp32, H=16 D=64 K=64)
            ("FULL_nopool_r2_fp32", IndexerMode.FULL, 2, doc_lens_realistic(2048), -1, -1, 8, 32, 32, torch.float32),
            ("FULL_pool_r1_H16D64K64", IndexerMode.FULL, 1, [512, 512], 4, 8, 16, 64, 64, torch.bfloat16),
        ]
        for idx_c, (name, mode, ratio, lens, cb, bs, H, D, K, dtype) in enumerate(cases):
            q, k, w, meta, N = make_inner_inputs(ratio, lens, H=H, D=D, seed=100 + idx_c, dtype=dtype)
            mod = build_inner(mode, ratio, H=H, D=D, K=K, cand_blocks=cb, block_size=bs)
            q1 = q.clone().requires_grad_(True)
            k1 = k.clone().requires_grad_(True)
            w1 = w.clone().requires_grad_(True)
            idx_r, sc_r, cand_r = ORIG_INNER_FORWARD(mod, q1, k1, w1, meta, candidates_BL1C=None)
            g_sc = torch.randn_like(sc_r)
            sc_r.backward(g_sc)

            q2 = q.clone().requires_grad_(True)
            k2 = k.clone().requires_grad_(True)
            w2 = w.clone().requires_grad_(True)
            idx_t, sc_t, cand_t = InnerIndexer.forward(mod, q2, k2, w2, meta, candidates_BL1C=None)
            sc_t.backward(g_sc)

            idx_eq = torch.equal(idx_r, idx_t)
            idx_mism = int((idx_r != idx_t).sum().item())
            if cb > 0:
                cand_mask_t = tc.candidate_blocks_to_mask(cand_t, N, bs)
                cand_eq = torch.equal(cand_r, cand_mask_t)
                cand_mism = int((cand_r != cand_mask_t).sum().item())
            else:
                cand_eq = cand_r is None and cand_t is None
                cand_mism = 0
            sc_ma, sc_mr, sc_inf, sc_nan = max_diff(sc_t, sc_r)
            dq_ma, _, _, _ = max_diff(q2.grad, q1.grad)
            dk_ma, _, _, _ = max_diff(k2.grad, k1.grad)
            dw_ma, _, _, _ = max_diff(w2.grad, w1.grad)
            print(
                f"  {name:26s}: idx_eq={str(idx_eq):5s} mism={idx_mism:4d} cand_eq={str(cand_eq):5s}({cand_mism}) "
                f"sc_abs={sc_ma:.2e} dq={dq_ma:.2e} dk={dk_ma:.2e} dw={dw_ma:.2e}",
                flush=True,
            )
            assert idx_eq, f"index mismatch on {name}: {idx_mism}"
            assert cand_eq, f"cand mismatch on {name}: {cand_mism}"
            assert sc_inf == 0 and sc_nan == 0 and sc_ma < 1e-2
            tol = 5e-2 if dtype == torch.bfloat16 else 5e-4
            assert dq_ma < tol and dk_ma < tol and dw_ma < tol, (name, dq_ma, dk_ma, dw_ma)

        # REINDEX mode tests: C=4 (base40) and C=16 (multi-tile > K), both compact int32 & bool mask!
        for C_test in (4, 16):
            q, k, w, meta, N = make_inner_inputs(1, doc_lens_realistic(8192), seed=300 + C_test)
            full_mod = build_inner(IndexerMode.FULL, 1, cand_blocks=C_test, block_size=8)
            re_mod = build_inner(IndexerMode.REINDEX, 1, cand_blocks=C_test, block_size=8)
            with torch.no_grad():
                _, _, cand_compact = InnerIndexer.forward(full_mod, q, k, w, meta, candidates_BL1C=None)
                cand_bool = tc.candidate_blocks_to_mask(cand_compact, N, 8)

            # Strict candidate-only reference (no out-of-candidate -inf picks)
            vis, ne, nv, ps = idx_mod._selection_mask(meta.cu_seq_q, meta.cu_seq_k, num_tokens=8192, num_cmp=N, compress_ratio=1)
            with torch.no_grad():
                s_ref = torch.einsum("thd,nd->thn", q, k)
                s_ref = (s_ref.relu() * w.unsqueeze(-1)).sum(dim=1).masked_fill(~(vis & cand_bool), -torch.inf)
                sel = s_ref.topk(32, dim=-1, sorted=False).indices
                ref_strict_idx = torch.where((vis & cand_bool).gather(-1, sel), sel - ps, -1).sort(dim=-1, descending=True).values

            # Full reference (with visibility-only padding rule)
            q1 = q.clone().requires_grad_(True)
            k1 = k.clone().requires_grad_(True)
            w1 = w.clone().requires_grad_(True)
            idx_r, sc_r, _ = ORIG_INNER_FORWARD(re_mod, q1, k1, w1, meta, candidates_BL1C=cand_bool)

            # TC REINDEX with compact int32 table
            q2 = q.clone().requires_grad_(True)
            k2 = k.clone().requires_grad_(True)
            w2 = w.clone().requires_grad_(True)
            idx_t, sc_t, _ = InnerIndexer.forward(re_mod, q2, k2, w2, meta, candidates_BL1C=cand_compact)

            # TC REINDEX with legacy bool mask (must match compact bitwise!)
            idx_tb, sc_tb, _ = InnerIndexer.forward(re_mod, q2.detach(), k2.detach(), w2.detach(), meta, candidates_BL1C=cand_bool)
            assert torch.equal(idx_t, idx_tb), "REINDEX bool-mask vs compact mismatch"

            strict_eq = torch.equal(idx_t, ref_strict_idx)
            vis_exact_rows = (idx_t == idx_r).all(dim=1).float().mean().item() * 100.0
            # Verify student fwd+bwd on identical indices
            g_sc = torch.randn_like(sc_t)
            sc_t.backward(g_sc)
            q3 = q.clone().requires_grad_(True)
            k3 = k.clone().requires_grad_(True)
            w3 = w.clone().requires_grad_(True)
            sc_ref_same = ORIG_STUDENT(q3, k3, w3, idx_t, meta.cu_seq_q, meta.cu_seq_k)
            sc_ref_same.backward(g_sc)
            sc_ma, _, sc_inf, _ = max_diff(sc_t, sc_ref_same)
            dq_ma = max_diff(q2.grad, q3.grad)[0]
            dk_ma = max_diff(k2.grad, k3.grad)[0]
            dw_ma = max_diff(w2.grad, w3.grad)[0]
            print(
                f"  REINDEX_pool_r1_C{C_test:<2d}       : strict_cand_eq={str(strict_eq):5s} vs_ref_vis_rows={vis_exact_rows:6.2f}% "
                f"sc_abs={sc_ma:.2e} dq={dq_ma:.2e} dk={dk_ma:.2e} dw={dw_ma:.2e}",
                flush=True,
            )
            assert strict_eq, f"REINDEX C={C_test} strict candidate mismatch!"
            if C_test >= 16:
                assert torch.equal(idx_t, idx_r), f"REINDEX C={C_test} should match ref vis_only 100%"
            assert sc_inf == 0 and sc_ma < 1e-2 and dq_ma < 5e-2 and dk_ma < 5e-2 and dw_ma < 5e-2

        # Check round_bf16=True vs round_bf16=False tie-break & student loss impact
        q, k, w, meta, N = make_inner_inputs(1, doc_lens_realistic(8192), seed=777)
        ps, ne, _ = tc.selection_params_tile(meta.cu_seq_q, meta.cu_seq_k, num_tokens=8192, ratio=1)
        idx_r1, _ = tc.inner_select_tc(q, k, w, ps, ne, topk=32, round_bf16=True)
        idx_r0, _ = tc.inner_select_tc(q, k, w, ps, ne, topk=32, round_bf16=False)
        s_r1 = tc.student_logits_tc(q, k, w, idx_r1, ps).float()
        s_r0 = tc.student_logits_tc(q, k, w, idx_r0, ps).float()
        # Compare log-softmax entropy / mean finite score
        fin1 = torch.where(idx_r1 >= 0, s_r1, torch.zeros_like(s_r1)).sum() / (idx_r1 >= 0).sum()
        fin0 = torch.where(idx_r0 >= 0, s_r0, torch.zeros_like(s_r0)).sum() / (idx_r0 >= 0).sum()
        overlap = (idx_r1 == idx_r0).float().mean().item() * 100.0
        print(
            f"  round_bf16=1 vs 0 ablation: elem_match={overlap:.2f}% mean_top32_score_r1={fin1.item():.6f} "
            f"r0={fin0.item():.6f} diff={abs(fin1.item()-fin0.item()):.2e} (default round_bf16=True gives 100.00% exact ref match)",
            flush=True,
        )
    finally:
        tc.uninstall_v41_tile_indexer_tc()


# ---------------------------------------------------------------------------
# 3. CUDA Graph capture + replay (diff=0 vs eager) on all 3 modes + teacher
# ---------------------------------------------------------------------------
def test_cuda_graph():
    print("\n[3] CUDA Graph capture/replay (diff=0 vs eager)", flush=True)
    tc.install_v41_tile_indexer_tc(tile_teacher=True, tile_inner=True)
    try:
        lens = doc_lens_realistic(8192)
        side = torch.cuda.Stream()

        # Precompute compact candidates for REINDEX test
        q_r1, k_r1, w_r1, meta_r1, N_r1 = make_inner_inputs(1, lens, seed=51)
        full_r1_mod = build_inner(IndexerMode.FULL, 1, cand_blocks=4, block_size=8)
        with torch.no_grad():
            _, _, cand_static = InnerIndexer.forward(full_r1_mod, q_r1, k_r1, w_r1, meta_r1, candidates_BL1C=None)

        graph_cases = [
            ("FULL_nopool_r2", IndexerMode.FULL, 2, -1, -1, None),
            ("FULL_pool_r1", IndexerMode.FULL, 1, 4, 8, None),
            ("REINDEX_pool_r1", IndexerMode.REINDEX, 1, 4, 8, cand_static),
        ]
        for cname, mode, ratio, cb, bs, c_in in graph_cases:
            q, k, w, meta, N = make_inner_inputs(ratio, lens, seed=60 + ratio)
            mod = build_inner(mode, ratio, cand_blocks=cb, block_size=bs)
            qs, ks, ws = q.detach().clone(), k.detach().clone(), w.detach().clone()

            # Warmup on side stream
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    qw = qs.clone().requires_grad_(True)
                    kw = ks.clone().requires_grad_(True)
                    ww = ws.clone().requires_grad_(True)
                    _, scw, _ = InnerIndexer.forward(mod, qw, kw, ww, meta, candidates_BL1C=c_in)
                    scw.float().sum().backward()
            torch.cuda.current_stream().wait_stream(side)

            qg = qs.clone().requires_grad_(True)
            kg = ks.clone().requires_grad_(True)
            wg = ws.clone().requires_grad_(True)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                qg.grad = None
                kg.grad = None
                wg.grad = None
                ig, scg, cg = InnerIndexer.forward(mod, qg, kg, wg, meta, candidates_BL1C=c_in)
                scg.float().sum().backward()
            g.replay()
            torch.cuda.synchronize()

            qe = qs.clone().requires_grad_(True)
            ke = ks.clone().requires_grad_(True)
            we = ws.clone().requires_grad_(True)
            ie, sce, ce = InnerIndexer.forward(mod, qe, ke, we, meta, candidates_BL1C=c_in)
            sce.float().sum().backward()
            torch.cuda.synchronize()

            idx_eq = torch.equal(ig, ie)
            cand_eq = (cg is None and ce is None) or torch.equal(cg, ce)
            sc_diff = max_diff(scg, sce)[0]
            dq_diff = max_diff(qg.grad, qe.grad)[0]
            dk_diff = max_diff(kg.grad, ke.grad)[0]
            dw_diff = max_diff(wg.grad, we.grad)[0]
            print(
                f"  {cname:16s}: idx_eq={idx_eq} cand_eq={cand_eq} sc_diff={sc_diff:.2e} "
                f"dq_diff={dq_diff:.2e} dk_diff={dk_diff:.2e} dw_diff={dw_diff:.2e}",
                flush=True,
            )
            assert idx_eq and cand_eq and sc_diff == 0.0 and dq_diff == 0.0 and dw_diff == 0.0
            assert dk_diff < 1e-2, dk_diff  # fp32 atomicAdd rounding to bf16
    finally:
        tc.uninstall_v41_tile_indexer_tc()


# ---------------------------------------------------------------------------
# 4. 30x repeatability check
# ---------------------------------------------------------------------------
def test_repeatability_30x():
    print("\n[4] 30x repeatability check (T=8192, all 3 base40 modes)", flush=True)
    tc.install_v41_tile_indexer_tc(tile_teacher=True, tile_inner=True)
    try:
        lens = doc_lens_realistic(8192)
        q1, k1, w1, meta1, _ = make_inner_inputs(1, lens, seed=91)
        full_mod = build_inner(IndexerMode.FULL, 1, cand_blocks=4, block_size=8)
        with torch.no_grad():
            _, _, cand0 = InnerIndexer.forward(full_mod, q1, k1, w1, meta1, candidates_BL1C=None)

        for cname, mode, ratio, cb, bs, c_in in [
            ("FULL_nopool_r2", IndexerMode.FULL, 2, -1, -1, None),
            ("FULL_pool_r1", IndexerMode.FULL, 1, 4, 8, None),
            ("REINDEX_pool_r1", IndexerMode.REINDEX, 1, 4, 8, cand0),
        ]:
            q, k, w, meta, _ = make_inner_inputs(ratio, lens, seed=95 + ratio)
            mod = build_inner(mode, ratio, cand_blocks=cb, block_size=bs)
            ref_idx = ref_sc = ref_c = ref_dq = ref_dw = ref_dk = None
            max_dk_drift = 0.0
            for rep in range(30):
                qr = q.clone().requires_grad_(True)
                kr = k.clone().requires_grad_(True)
                wr = w.clone().requires_grad_(True)
                idx, sc, c = InnerIndexer.forward(mod, qr, kr, wr, meta, candidates_BL1C=c_in)
                sc.float().sum().backward()
                if rep == 0:
                    ref_idx, ref_sc, ref_c = idx.clone(), sc.clone(), None if c is None else c.clone()
                    ref_dq, ref_dk, ref_dw = qr.grad.clone(), kr.grad.clone(), wr.grad.clone()
                else:
                    assert torch.equal(idx, ref_idx), f"{cname} rep {rep} idx mismatch"
                    assert torch.equal(sc, ref_sc), f"{cname} rep {rep} sc mismatch"
                    if ref_c is not None:
                        assert torch.equal(c, ref_c), f"{cname} rep {rep} cand mismatch"
                    assert torch.equal(qr.grad, ref_dq), f"{cname} rep {rep} dq mismatch"
                    assert torch.equal(wr.grad, ref_dw), f"{cname} rep {rep} dw mismatch"
                    max_dk_drift = max(max_dk_drift, max_diff(kr.grad, ref_dk)[0])
            print(f"  {cname:16s}: 30/30 bitwise identical (idx, cand, scores, dq, dw); dk max_drift={max_dk_drift:.2e}", flush=True)
            assert max_dk_drift < 1e-2
    finally:
        tc.uninstall_v41_tile_indexer_tc()


# ---------------------------------------------------------------------------
# 5. Cold-L2 AAAA BBBB Benchmark + True SOL% + Step-Equiv ms
# ---------------------------------------------------------------------------
def test_benchmarks():
    print("\n[5] Cold-L2 (256MiB) AAAA BBBB Benchmarks & True SOL% (RTX PRO 4500 SM120)", flush=True)
    results = {}

    # 5A. Standalone selection kernel SOL% at T=8192 across single_8192, 4x2048, 32docs_real
    print("\n  --- 5A. Selection kernel cold-L2 AAAA BBBB (vs v41_tile_indexer selection) @ T=8192 ---", flush=True)
    T = 8192
    for lname, doc_lens in [("single_8192", [8192]), ("4x2048", [2048] * 4), ("32docs_real", doc_lens_realistic(8192))]:
        for mname, ratio, cb in [("FULL_nopool_r2", 2, -1), ("FULL_pool_r1", 1, 4)]:
            q, k, w, meta, N = make_inner_inputs(ratio, doc_lens, seed=200 + ratio)
            vis, ne_r, nv_r, ps_r = idx_mod._selection_mask(
                meta.cu_seq_q, meta.cu_seq_k, num_tokens=T, num_cmp=N, compress_ratio=ratio
            )
            V = int(vis.sum().item())
            flops_min = 2 * V * 8 * 32
            # Min HBM bytes: Q(T*8*32*2) + K(N*32*2) + W(T*8*2) + ps/ne(T*8) + idx(T*32*8) + cand(T*4*4 if pool)
            bytes_min = T * 8 * 32 * 2 + N * 32 * 2 + T * 8 * 2 + T * 8 + T * 32 * 8 + (T * cb * 4 if cb > 0 else 0)
            t_comp_202 = flops_min / (PEAK_BF16_TFLOPS_RATED * 1e12) * 1e6
            t_comp_144 = flops_min / (PEAK_BF16_TFLOPS_SUSTAINED * 1e12) * 1e6
            t_mem = bytes_min / (PEAK_GDDR7_RO_GBS * 1e9) * 1e6
            t_sol_202 = max(t_comp_202, t_mem)
            t_sol_144 = max(t_comp_144, t_mem)
            bound = "Compute" if t_comp_202 >= t_mem else "Memory"

            ps, ne, nv = tc.selection_params_tile(meta.cu_seq_q, meta.cu_seq_k, num_tokens=T, ratio=ratio)
            full_mod = build_inner(IndexerMode.FULL, ratio, cand_blocks=cb, block_size=8 if cb > 0 else -1)

            def fn_v1_sel():
                with torch.no_grad():
                    sc = v1_tile.inner_scores_tile(q, k, w, ps, ne)
                    if cb > 0:
                        _ = full_mod.select_candidate_blocks(sc, ne, nv, cb, 8)
                    sel = sc.topk(32, dim=-1, sorted=False).indices
                    loc = torch.where((sel >= ps) & (sel <= ne), sel - ps, -1)
                    return loc.sort(dim=-1, descending=True).values

            def fn_tc_sel():
                return tc.inner_select_tc(
                    q, k, w, ps, ne, topk=32,
                    candidate_topk_blocks=cb, candidate_block_size=8 if cb > 0 else -1,
                )

            v1_mean, v1_med, tc_mean, tc_med = bench_cold_aaaa_bbbb(fn_v1_sel, fn_tc_sel)
            sol_202 = t_sol_202 / tc_mean * 100.0
            sol_144 = t_sol_144 / tc_mean * 100.0
            eff_tf = flops_min / (tc_mean * 1e-6) / 1e12
            eff_gbs = bytes_min / (tc_mean * 1e-6) / 1e9
            print(
                f"  {lname:11s} {mname:15s} [{bound:7s}]: v1={v1_mean:7.1f}us tc={tc_mean:6.1f}us (med={tc_med:5.1f}) "
                f"spd={v1_mean/tc_mean:5.1f}x | T_sol(202/144)={t_sol_202:5.1f}/{t_sol_144:5.1f}us "
                f"SOL={sol_202:5.1f}%/{sol_144:5.1f}% | {eff_tf:5.1f}TF {eff_gbs:5.1f}GB/s",
                flush=True,
            )
            results[f"sel_{lname}_{mname}"] = dict(
                v1_us=v1_mean, tc_us=tc_mean, speedup=v1_mean / tc_mean,
                t_sol_202=t_sol_202, t_sol_144=t_sol_144, sol_202=sol_202, sol_144=sol_144,
                eff_tf=eff_tf, eff_gbs=eff_gbs, bound=bound,
            )

    # REINDEX standalone @ T=8192 (32docs_real)
    q, k, w, meta, N = make_inner_inputs(1, doc_lens_realistic(8192), seed=250)
    ps, ne, nv = tc.selection_params_tile(meta.cu_seq_q, meta.cu_seq_k, num_tokens=T, ratio=1)
    _, cb_compact = tc.inner_select_tc(q, k, w, ps, ne, topk=32, candidate_topk_blocks=4, candidate_block_size=8)
    cb_bool = tc.candidate_blocks_to_mask(cb_compact, N, 8)
    bytes_re = T * 8 * 32 * 2 + N * 32 * 2 + T * 8 * 2 + T * 4 * 4 + T * 8 + T * 32 * 8
    t_sol_re = bytes_re / (PEAK_GDDR7_RO_GBS * 1e9) * 1e6

    def fn_v1_re():
        with torch.no_grad():
            sc = v1_tile.inner_scores_tile(q, k, w, ps, ne, candidates_BLN=cb_bool)
            sel = sc.topk(32, dim=-1, sorted=False).indices
            loc = torch.where((sel >= ps) & (sel <= ne), sel - ps, -1)
            return loc.sort(dim=-1, descending=True).values

    def fn_tc_re():
        return tc.inner_reindex_tc(q, k, w, cb_compact, ps, ne, topk=32, candidate_topk_blocks=4, candidate_block_size=8)

    v1_mean, _, tc_mean, tc_med = bench_cold_aaaa_bbbb(fn_v1_re, fn_tc_re)
    sol_re = t_sol_re / tc_mean * 100.0
    print(
        f"  {'32docs_real':11s} {'REINDEX_pool_r1':15s} [Memory ]: v1={v1_mean:7.1f}us tc={tc_mean:6.1f}us (med={tc_med:5.1f}) "
        f"spd={v1_mean/tc_mean:5.1f}x | T_sol={t_sol_re:5.1f}us SOL={sol_re:5.1f}% | {bytes_re/(tc_mean*1e-6)/1e9:5.1f}GB/s",
        flush=True,
    )
    results["sel_32docs_real_REINDEX_pool_r1"] = dict(
        v1_us=v1_mean, tc_us=tc_mean, speedup=v1_mean / tc_mean, t_sol=t_sol_re, sol_mem=sol_re
    )

    # 5B. Full InnerIndexer fwd+bwd step-equivalent @ T=8192 (32docs_real AND 4x2048) AND @ T=2048
    for T_bench, lname, doc_lens in [
        (8192, "32docs_real_T8192", doc_lens_realistic(8192)),
        (8192, "4x2048_T8192", [2048] * 4),
        (2048, "8docs_real_T2048", doc_lens_realistic(2048)),
    ]:
        print(f"\n  --- 5B. End-to-End InnerIndexer fwd+bwd step-equiv ({lname}) ---", flush=True)
        q_r1, k_r1, w_r1, meta_r1, N_r1 = make_inner_inputs(1, doc_lens, seed=401)
        ps1, ne1, nv1 = tc.selection_params_tile(meta_r1.cu_seq_q, meta_r1.cu_seq_k, num_tokens=T_bench, ratio=1)
        _, cb_compact = tc.inner_select_tc(q_r1, k_r1, w_r1, ps1, ne1, topk=32, candidate_topk_blocks=4, candidate_block_size=8)
        cb_bool = tc.candidate_blocks_to_mask(cb_compact, N_r1, 8)

        modes = [
            ("FULL_nopool_r2", IndexerMode.FULL, 2, -1, -1, None, None, 3),
            ("FULL_pool_r1", IndexerMode.FULL, 1, 4, 8, None, None, 1),
            ("REINDEX_pool_r1", IndexerMode.REINDEX, 1, 4, 8, cb_bool, cb_compact, 4),
        ]
        step_v1_ms = 0.0
        step_tc_ms = 0.0
        step_ref_ms = 0.0
        for mname, mode, ratio, cb, bs, c_v1, c_tc, layers in modes:
            q, k, w, meta, _ = make_inner_inputs(ratio, doc_lens, seed=410 + ratio)
            mod = build_inner(mode, ratio, cand_blocks=cb, block_size=bs)
            g_ones = torch.ones((T_bench, 32), dtype=torch.bfloat16, device=DEV)

            # Build v1 and tc callables with patched methods bound directly
            v1_tile.install_v41_tile_indexer(tile_teacher=False, tile_inner=True)
            v1_fwd = InnerIndexer.forward
            v1_tile.uninstall_v41_tile_indexer()

            tc.install_v41_tile_indexer_tc(tile_teacher=False, tile_inner=True)
            tc_fwd = InnerIndexer.forward
            tc.uninstall_v41_tile_indexer_tc()

            q_a = q.clone().requires_grad_(True)
            k_a = k.clone().requires_grad_(True)
            w_a = w.clone().requires_grad_(True)
            q_b = q.clone().requires_grad_(True)
            k_b = k.clone().requires_grad_(True)
            w_b = w.clone().requires_grad_(True)

            def run_v1():
                q_a.grad = k_a.grad = w_a.grad = None
                _, sc, _ = v1_fwd(mod, q_a, k_a, w_a, meta, candidates_BL1C=c_v1)
                sc.backward(g_ones)

            def run_tc():
                q_b.grad = k_b.grad = w_b.grad = None
                _, sc, _ = tc_fwd(mod, q_b, k_b, w_b, meta, candidates_BL1C=c_tc)
                sc.backward(g_ones)

            def run_ref():
                q_a.grad = k_a.grad = w_a.grad = None
                _, sc, _ = ORIG_INNER_FORWARD(mod, q_a, k_a, w_a, meta, candidates_BL1C=c_v1)
                sc.backward(g_ones)

            v1_us, _, tc_us, _ = bench_cold_aaaa_bbbb(run_v1, run_tc, groups=3, per_group=6, warmup=3)
            ref_us, _, _, _ = bench_cold_aaaa_bbbb(run_ref, run_tc, groups=2, per_group=4, warmup=2)
            print(
                f"  {mname:16s} (x{layers}): ref={ref_us:7.1f}us v1={v1_us:7.1f}us tc={tc_us:6.1f}us "
                f"spd_vs_v1={v1_us/tc_us:5.1f}x spd_vs_ref={ref_us/tc_us:5.1f}x",
                flush=True,
            )
            step_ref_ms += layers * ref_us / 1000.0
            step_v1_ms += layers * v1_us / 1000.0
            step_tc_ms += layers * tc_us / 1000.0
            results[f"e2e_{lname}_{mname}"] = dict(ref_us=ref_us, v1_us=v1_us, tc_us=tc_us)
        print(
            f"  >> STEP-EQUIV ({lname}, 3xr2 + 1xr1pool + 4xREINDEX): "
            f"ref={step_ref_ms:.3f}ms v1={step_v1_ms:.3f}ms tc={step_tc_ms:.3f}ms "
            f"(vs_v1={step_v1_ms/step_tc_ms:.2f}x, vs_ref={step_ref_ms/step_tc_ms:.2f}x)",
            flush=True,
        )
        results[f"step_{lname}"] = dict(ref_ms=step_ref_ms, v1_ms=step_v1_ms, tc_ms=step_tc_ms)

    print("RESULTS_JSON=" + json.dumps(results), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()
    print(
        f"[env] torch={torch.__version__} triton={triton.__version__} "
        f"device={torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability()}",
        flush=True,
    )
    torch.manual_seed(0)
    test_selection_params()
    test_equivalence()
    test_cuda_graph()
    test_repeatability_30x()
    if not args.skip_bench:
        test_benchmarks()
    print("\nALL INDEXER_TC TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()

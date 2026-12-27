"""DKA SM120 verification & cold-L2 AAAA BBBB benchmark for recipes.v41_attn_sm120.

Run on the pod inside `flock /work/gpu.lock` with the standard env prefix.
Verifies:
1. Forward + backward numerical equivalence vs FP32 reference and stock fused
   across uniform/skewed packed docs, window-only (TOPK=0), sparse-only (WIN=0),
   dense mode (cu_seqlens=None w/ OOB sentinels), share_kv=False, non-pow2 D,
   H=12, B=2, TOPK=48, and all-invalid (-1) kv_indices.
2. CUDA Graph capture + replay with new inputs & new kv_indices (diff == 0 vs eager).
3. 30x bitwise repeatability check (max_diff == 0 across all 30 runs).
4. Cold-L2 (>=256 MiB flush) AAAA BBBB alternating benchmark (discarding first
   sample per group) + Kineto kernel breakdown + true SM120 T_SOL & SOL%.
"""

from __future__ import annotations

import sys
import torch
import triton

sys.path.insert(0, "/work/repo")

from attn_gym.sparse import AuxRequest, gather_attn  # noqa: E402
from attn_gym.sparse.gather_attn.impl.triton import backward as bwd_mod  # noqa: E402
from recipes.v41_attn_sm120 import (  # noqa: E402
    gather_attn_bwd_dsparse_kv_sm120,
    install_v41_attn_sm120,
    uninstall_v41_attn_sm120,
)

# Measured RTX PRO 4500 Blackwell (SM120) hardware baselines (dka_context.md)
DRAM_READ_BW_GBS = 736.7
DRAM_COPY_BW_GBS = 703.4
BF16_PEAK_TFLOPS = 234.0  # @ 2790 MHz
BF16_SUST_TFLOPS = 144.0
FP32_PEAK_TFLOPS = 82 * 256 * 2.790 / 1000.0  # 58.57 TFLOPS @ 2790 MHz
L2_SCATTER_BW_GBS = 3743.0  # measured on this RTX PRO 4500

DEV = torch.device("cuda:0")
FLUSH_BUF = torch.ones(256 * 1024 * 1024 // 4, dtype=torch.int32, device=DEV)


def make_packed_inputs(
    B=1,
    H=4,
    S=8192,
    N=4096,
    D=64,
    TOPK=32,
    WIN=128,
    *,
    share_kv=True,
    skewed=False,
    packed=True,
    all_invalid=False,
    dtype=torch.bfloat16,
    seed=42,
):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    kv_h = 1 if share_kv else H
    q = (torch.randn(B, H, S, D, device=DEV, dtype=dtype, generator=gen) * 0.5).contiguous()
    local_kv = (torch.randn(B, kv_h, S, D, device=DEV, dtype=dtype, generator=gen) * 0.5).contiguous()
    sparse_kv = (torch.randn(B, kv_h, N, D, device=DEV, dtype=dtype, generator=gen) * 0.5).contiguous()
    sink = torch.randn(H, device=DEV, dtype=torch.float32, generator=gen) * 0.2
    go = (torch.randn(B, H, S, D, device=DEV, dtype=dtype, generator=gen) * 0.5).contiguous()

    if packed:
        n_docs = max(1, min(8, S // 128))
        doc_len = S // n_docs
        cu_q = torch.zeros(129, device=DEV, dtype=torch.int32)
        cu_k = torch.zeros(129, device=DEV, dtype=torch.int32)
        pos_q = 0
        pos_k = 0
        ratio = max(1, S // max(1, N)) if N > 0 else 2
        for i in range(n_docs):
            dl_q = doc_len if i < n_docs - 1 else (S - pos_q)
            dl_k = (dl_q // ratio) if i < n_docs - 1 else (N - pos_k)
            pos_q += dl_q
            pos_k += dl_k
            cu_q[i + 1] = pos_q
            cu_k[i + 1] = pos_k
        cu_q[n_docs + 1 :] = S
        cu_k[n_docs + 1 :] = N
    else:
        cu_q = None
        cu_k = None

    kv_idx = torch.full((B, S, TOPK), -1, device=DEV, dtype=torch.long)
    if TOPK > 0 and N > 0 and not all_invalid:
        if packed:
            for b in range(B):
                for d_i in range(n_docs):
                    qs = int(cu_q[d_i].item())
                    qe = int(cu_q[d_i + 1].item())
                    ks = int(cu_k[d_i].item())
                    ke = int(cu_k[d_i + 1].item())
                    pool = ke - ks
                    if pool <= 0:
                        continue
                    for t in range(qe - qs):
                        avail = min(pool, max(0, (t + 1) // max(1, S // N)))
                        if avail <= 0:
                            continue
                        k_use = min(TOPK, avail)
                        if skewed and avail > 8 and k_use > 8:
                            s0 = torch.arange(8, device=DEV)
                            s1 = torch.randperm(avail - 8, device=DEV, generator=gen)[: k_use - 8] + 8
                            kv_idx[b, qs + t, :k_use] = torch.cat([s0, s1])
                        elif skewed:
                            kv_idx[b, qs + t, :k_use] = torch.arange(k_use, device=DEV)
                        else:
                            kv_idx[b, qs + t, :k_use] = torch.randperm(avail, device=DEV, generator=gen)[:k_use]
        else:
            for b in range(B):
                for t in range(S):
                    avail = min(N, max(1, (t + 1) // max(1, S // max(1, N))))
                    k_use = min(TOPK, avail)
                    kv_idx[b, t, :k_use] = torch.randperm(avail, device=DEV, generator=gen)[:k_use]
                # Inject out-of-bounds positive and negative sentinels to test clamping!
                kv_idx[b, 0, 0] = N + 50000
                if TOPK > 1:
                    kv_idx[b, 0, 1] = -99
    return q, local_kv, sparse_kv, kv_idx, sink, cu_q, cu_k, go, WIN, D ** -0.5


def run_fwd_bwd(q0, lk0, sk0, kv_idx, sink0, cu_q, cu_k, go, win, scale, impl="fused"):
    q = q0.detach().clone().requires_grad_(True)
    lk = lk0.detach().clone().requires_grad_(True)
    sk = sk0.detach().clone().requires_grad_(True)
    sink = sink0.detach().clone().requires_grad_(True)
    out, aux = gather_attn(
        q,
        lk,
        sk,
        kv_idx,
        attention_sink=sink,
        sliding_window_size=win,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        scale=scale,
        impl=impl,
        return_aux=AuxRequest(lse=True),
    )
    out.backward(go)
    return (
        out.detach(),
        aux.lse.detach(),
        q.grad.detach(),
        lk.grad.detach(),
        sk.grad.detach(),
        sink.grad.detach(),
    )


def rel_l2(a, b):
    denom = b.float().norm().clamp_min(1e-12)
    return ((a.float() - b.float()).norm() / denom).item()


def check_accuracy_case(name, **kwargs):
    q, lk, sk, kv_idx, sink, cu_q, cu_k, go, win, scale = make_packed_inputs(**kwargs)
    uninstall_v41_attn_sm120()
    st = run_fwd_bwd(q, lk, sk, kv_idx, sink, cu_q, cu_k, go, win, scale, impl="fused")

    # FP32 ground truth when small enough or for base40
    use_fp32_ref = (q.shape[2] <= 8192 and q.shape[0] == 1 and q.shape[1] <= 8)
    fp32 = (
        run_fwd_bwd(
            q.float(), lk.float(), sk.float(), kv_idx, sink.float(), cu_q, cu_k, go.float(), win, scale, impl="reference"
        )
        if use_fp32_ref
        else None
    )

    install_v41_attn_sm120()
    opt = run_fwd_bwd(q, lk, sk, kv_idx, sink, cu_q, cu_k, go, win, scale, impl="fused")
    torch.cuda.synchronize()

    names = ("out", "lse", "dQ", "dLK", "dSK", "dSink")
    parts = []
    for i, nm in enumerate(names):
        a, b = opt[i], st[i]
        assert torch.isfinite(a).all(), f"{name}/{nm} non-finite!"
        if a.numel() == 0:
            parts.append(f"{nm}=empty")
            continue
        r_st = rel_l2(a, b)
        m_st = (a.float() - b.float()).abs().max().item()
        if fp32 is not None:
            r_opt_f = rel_l2(a, fp32[i])
            r_st_f = rel_l2(b, fp32[i])
            parts.append(f"{nm}(vs_fp32={r_opt_f:.2e}/st={r_st_f:.2e},vs_st_rel={r_st:.2e})")
            # Must stay within tight bf16 tolerance (<= 2x stock error + 5e-3)
            tol_rel = max(8e-3, 2.0 * r_st_f + 2e-3)
            assert r_opt_f <= tol_rel, f"{name}/{nm} rel_l2 vs fp32 too large: {r_opt_f} > {tol_rel}"
        else:
            parts.append(f"{nm}(vs_st_rel={r_st:.2e},max={m_st:.2e})")
            assert r_st <= 1.2e-2, f"{name}/{nm} rel_l2 vs stock too large: {r_st}"
    print(f"ACC PASS [{name:22s}]: " + "  ".join(parts), flush=True)


def check_cuda_graph_and_30x():
    print("\n=== CUDA Graph Capture + Replay (diff==0 vs eager) & 30x Repeatability ===", flush=True)
    install_v41_attn_sm120()
    q0, lk0, sk0, kv0, sink0, cu_q0, cu_k0, go0, win, scale = make_packed_inputs(
        B=1, H=4, S=8192, N=4096, D=64, TOPK=32, WIN=128, share_kv=True, skewed=True, seed=101
    )

    # Warmup on side stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run_fwd_bwd(q0, lk0, sk0, kv0, sink0, cu_q0, cu_k0, go0, win, scale, impl="fused")
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    sq = q0.clone().requires_grad_(True)
    slk = lk0.clone().requires_grad_(True)
    ssk = sk0.clone().requires_grad_(True)
    ssink = sink0.clone().requires_grad_(True)
    skv = kv0.clone()
    scuq = cu_q0.clone()
    scuk = cu_k0.clone()
    sgo = go0.clone()
    sq.grad = torch.zeros_like(sq)
    slk.grad = torch.zeros_like(slk)
    ssk.grad = torch.zeros_like(ssk)
    ssink.grad = torch.zeros_like(ssink)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sout, saux = gather_attn(
            sq,
            slk,
            ssk,
            skv,
            attention_sink=ssink,
            sliding_window_size=win,
            cu_seqlens=scuq,
            cu_seqlens_k=scuk,
            scale=scale,
            impl="fused",
            return_aux=AuxRequest(lse=True),
        )
        sout.backward(sgo)
    torch.cuda.synchronize()

    # Replay with completely NEW inputs and NEW kv_indices!
    q1, lk1, sk1, kv1, sink1, cu_q1, cu_k1, go1, _, _ = make_packed_inputs(
        B=1, H=4, S=8192, N=4096, D=64, TOPK=32, WIN=128, share_kv=True, skewed=True, seed=202
    )
    with torch.no_grad():
        sq.copy_(q1)
        slk.copy_(lk1)
        ssk.copy_(sk1)
        ssink.copy_(sink1)
        skv.copy_(kv1)
        scuq.copy_(cu_q1)
        scuk.copy_(cu_k1)
        sgo.copy_(go1)
        sq.grad.zero_()
        slk.grad.zero_()
        ssk.grad.zero_()
        ssink.grad.zero_()
    graph.replay()
    torch.cuda.synchronize()

    eager = run_fwd_bwd(q1, lk1, sk1, kv1, sink1, cu_q1, cu_k1, go1, win, scale, impl="fused")
    cg_out = (sout.detach(), saux.lse.detach(), sq.grad.detach(), slk.grad.detach(), ssk.grad.detach(), ssink.grad.detach())
    cg_diffs = [(a.float() - b.float()).abs().max().item() for a, b in zip(cg_out, eager)]
    print(
        f"CUDA_GRAPH replay vs eager max_abs: out={cg_diffs[0]:.1e} lse={cg_diffs[1]:.1e} "
        f"dQ={cg_diffs[2]:.1e} dLK={cg_diffs[3]:.1e} dSK={cg_diffs[4]:.1e} dSink={cg_diffs[5]:.1e}",
        flush=True,
    )
    assert all(d == 0.0 for d in cg_diffs), f"CUDA Graph diff != 0: {cg_diffs}"

    # 30x repeatability check (bitwise identical!)
    max_rep_diffs = [0.0] * 6
    for rep in range(30):
        cur = run_fwd_bwd(q1, lk1, sk1, kv1, sink1, cu_q1, cu_k1, go1, win, scale, impl="fused")
        for i in range(6):
            d = (cur[i].float() - eager[i].float()).abs().max().item()
            if d > max_rep_diffs[i]:
                max_rep_diffs[i] = d
    print(
        f"REPEATABILITY 30x max_abs: out={max_rep_diffs[0]:.1e} lse={max_rep_diffs[1]:.1e} "
        f"dQ={max_rep_diffs[2]:.1e} dLK={max_rep_diffs[3]:.1e} dSK={max_rep_diffs[4]:.1e} dSink={max_rep_diffs[5]:.1e}",
        flush=True,
    )
    assert all(d == 0.0 for d in max_rep_diffs), f"30x repeatability diff != 0: {max_rep_diffs}"


def bench_aaaa_bbbb(fn_a, fn_b, groups=4, per_group=5, warmups=3):
    """Cold-L2 AAAA BBBB alternating benchmark, discarding first call per group."""
    for _ in range(warmups):
        fn_a()
        fn_b()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    a_us, b_us = [], []
    for _ in range(groups):
        for i in range(per_group):
            FLUSH_BUF.sum()
            torch.cuda._sleep(100000)
            s.record()
            fn_a()
            e.record()
            e.synchronize()
            if i > 0:
                a_us.append(s.elapsed_time(e) * 1000.0)
        for i in range(per_group):
            FLUSH_BUF.sum()
            torch.cuda._sleep(100000)
            s.record()
            fn_b()
            e.record()
            e.synchronize()
            if i > 0:
                b_us.append(s.elapsed_time(e) * 1000.0)
    a_mean = sum(a_us) / len(a_us)
    b_mean = sum(b_us) / len(b_us)
    a_med = sorted(a_us)[len(a_us) // 2]
    b_med = sorted(b_us)[len(b_us) // 2]
    return (a_mean, a_med), (b_mean, b_med)


def kineto_breakdown(fn, iters=10):
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], acc_events=True) as prof:
        for _ in range(iters):
            FLUSH_BUF.sum()
            fn()
        torch.cuda.synchronize()
    rows = []
    for ev in sorted(prof.key_averages(), key=lambda x: -getattr(x, "device_time_total", 0)):
        if "ReduceOp<long" in ev.key or "converting_copy_kernel" in ev.key:
            continue
        dt = getattr(ev, "device_time_total", 0)
        if dt > 0 and ev.count > 0:
            rows.append((dt / ev.count, ev.count, ev.key))
    return rows


def run_benchmarks():
    print("\n=== Cold-L2 AAAA BBBB Benchmarks & True SM120 SOL% (base40_v32k: B=1,H=4,S=8192,N=4096,D=64,K=32,W=128) ===", flush=True)
    for dist_name, skewed in [("uniform_causal", False), ("skewed_causal", True)]:
        q, lk, sk, kv_idx, sink, cu_q, cu_k, go, win, scale = make_packed_inputs(
            B=1, H=4, S=8192, N=4096, D=64, TOPK=32, WIN=128, share_kv=True, skewed=skewed, seed=42
        )
        print(f"\n--- Distribution: {dist_name} ---", flush=True)

        # Prepare stock inputs for backward-only & standalone dsparse_kv
        uninstall_v41_attn_sm120()
        out_st, lse_st, sel_q_st, blk_st = torch.ops.attn_gym._gather_attn_fwd.default(
            q, sk, lk, kv_idx, sink, cu_q, cu_k, win, True, scale, True
        )
        sp_exp = sk.expand(-1, 4, -1, -1)
        ref_part = torch.empty(sp_exp.shape, device=DEV, dtype=sk.dtype)
        delta_pre = (go.float() * out_st.float()).sum(dim=-1).contiguous()

        # 1) Standalone _gather_attn_bwd_dsparse_kv (direct CSR vs stock _BWD_DSPARSE_KV)
        def stock_dsparse():
            bwd_mod._BWD_DSPARSE_KV[(4096, 4)](
                q, sp_exp, sel_q_st, blk_st, out_st, go, lse_st, ref_part,
                QUERY_STRIDES=q.stride(), SPARSE_KV_STRIDES=sp_exp.stride(),
                SELECTED_QUERIES_STRIDES=sel_q_st.stride(), BLOCK_OFFSETS_STRIDES=blk_st.stride(),
                LSE_STRIDES=lse_st.stride(), GRAD_SPARSE_KV_STRIDES=ref_part.stride(),
                H=4, S=8192, D=64, SPARSE_SEQ_LEN=4096, TOPK=32, SCALE=scale, WIDE=False, BLOCK_D=64,
            )
            return ref_part.sum(dim=1, keepdim=True)

        def opt_dsparse_standalone():
            return gather_attn_bwd_dsparse_kv_sm120(
                q, sk, sel_q_st, blk_st, out_st, go, lse_st,
                scale=scale, topk=32, share_kv=True, delta=delta_pre, entries_are_flat=False,
            )

        (st_ds_avg, st_ds_med), (opt_ds_avg, opt_ds_med) = bench_aaaa_bbbb(stock_dsparse, opt_dsparse_standalone)
        # True T_SOL for standalone dsparse_kv:
        # DRAM unique bytes w/ delta = Q(4.194) + dO(4.194) + lse(0.131) + delta(0.131) + sk(0.524) + sq(1.049) + bo(0.016) + dsk(0.524) = 10.764 MB
        # DRAM unique bytes w/ O = 14.827 MB -> T_SOL_dram = 14.827/736.7 = 20.13 us (w/ delta: 14.61 us)
        # CSR L2 gather floor = 253952 * 4 * 256B = 260.0 MB / 3743 GB/s = 69.5 us
        t_sol_ds_dram = 14.827 / DRAM_READ_BW_GBS * 1000.0
        t_sol_ds_l2 = 260.047 / L2_SCATTER_BW_GBS * 1000.0
        print(
            f"1) Standalone dsparse_kv (direct CSR): stock={st_ds_avg:.1f}us (med {st_ds_med:.1f}us) -> "
            f"opt_csr={opt_ds_avg:.1f}us (med {opt_ds_med:.1f}us) [{st_ds_avg/opt_ds_avg:.2f}x] | "
            f"T_SOL_dram={t_sol_ds_dram:.2f}us ({t_sol_ds_dram/opt_ds_avg*100:.1f}%), "
            f"CSR_L2_floor={t_sol_ds_l2:.1f}us ({t_sol_ds_l2/opt_ds_avg*100:.1f}%)",
            flush=True,
        )

        # 2) Full gather_attn BACKWARD (stock vs SM120 2-stage TC + TMA)
        def stock_bwd():
            uninstall_v41_attn_sm120()
            return torch.ops.attn_gym._gather_attn_bwd.default(
                q, sk, lk, kv_idx, sel_q_st, blk_st, sink, cu_q, cu_k, out_st, lse_st, go, win, True, scale
            )

        install_v41_attn_sm120()
        out_opt, lse_opt, sel_q_opt, blk_opt = torch.ops.attn_gym._gather_attn_fwd.default(
            q, sk, lk, kv_idx, sink, cu_q, cu_k, win, True, scale, True
        )

        # Pre-bind the two launchers directly so AAAA BBBB doesn't spend host time monkeypatching inside timed region
        from recipes.v41_attn_sm120 import _ORIG, launch_backward_sm120

        orig_bwd = _ORIG["launch_backward"]
        lk_exp = lk.expand(-1, 4, -1, -1)

        def stock_bwd_direct():
            return orig_bwd(
                q, sp_exp, lk_exp, kv_idx, sel_q_st, blk_st, sink, cu_q, cu_k, out_st, lse_st, go, win, True, scale
            )

        def opt_bwd_direct():
            return launch_backward_sm120(
                q, sp_exp, lk_exp, kv_idx, sel_q_opt, blk_opt, sink, cu_q, cu_k, out_opt, lse_opt, go, win, True, scale
            )

        (st_b_avg, st_b_med), (opt_b_avg, opt_b_med) = bench_aaaa_bbbb(stock_bwd_direct, opt_bwd_direct)
        # True T_SOL for full backward:
        # Min unique DRAM bytes = Q(4.194) + O(4.194) + dO(4.194) + lk(1.049) + sk(0.524) + kv_idx(2.097) + sel_q(1.049) + blk(0.016) + lse(0.131)
        #                       + dQ(4.194) + dLK(1.049) + dSK(0.524) = 23.215 MB
        # At 736.7 GB/s (or 720 GB/s blended): T_SOL_dram = 23.215 / 736.7 * 1000 = 31.51 us
        # Compute FLOPs = sparse(0.650 GFLOP) + local(2.56 GFLOP) = 3.21 GFLOP / 234 TFLOPS = 13.72 us (144 TFLOPS sust = 22.3 us)
        t_sol_bwd = 23.215 / DRAM_READ_BW_GBS * 1000.0
        print(
            f"2) Full gather_attn BWD:               stock={st_b_avg:.1f}us (med {st_b_med:.1f}us) -> "
            f"opt={opt_b_avg:.1f}us (med {opt_b_med:.1f}us) [{st_b_avg/opt_b_avg:.2f}x] | "
            f"T_SOL={t_sol_bwd:.2f}us, SOL%={t_sol_bwd/opt_b_avg*100:.1f}%",
            flush=True,
        )

        # 3) Full gather_attn FWD + MAP + BWD end-to-end
        orig_fwd = _ORIG["launch_forward"]
        orig_map = _ORIG["build_index_query_map"]
        from recipes.v41_attn_sm120 import build_index_query_map_sm120, launch_forward_sm120

        def stock_e2e():
            o, l = orig_fwd(q, sp_exp, lk_exp, kv_idx, sink, cu_q, cu_k, win, scale)
            sq_, bo_ = orig_map(kv_idx, 4096, cu_q, cu_k)
            return orig_bwd(q, sp_exp, lk_exp, kv_idx, sq_, bo_, sink, cu_q, cu_k, o, l, go, win, True, scale)

        def opt_e2e():
            o, l = launch_forward_sm120(q, sp_exp, lk_exp, kv_idx, sink, cu_q, cu_k, win, scale)
            sq_, bo_ = build_index_query_map_sm120(kv_idx, 4096, cu_q, cu_k)
            return launch_backward_sm120(q, sp_exp, lk_exp, kv_idx, sq_, bo_, sink, cu_q, cu_k, o, l, go, win, True, scale)

        (st_e_avg, st_e_med), (opt_e_avg, opt_e_med) = bench_aaaa_bbbb(stock_e2e, opt_e2e)
        # True T_SOL for full fwd+map+bwd:
        # Fwd unique reads+writes: Q(4.194)+lk(1.049)+sk(0.524)+kv_idx(2.097)+O(4.194)+lse(0.131) = 12.19 MB (16.5 us)
        # Map: kv_idx(2.097)+sq(1.049)+bo(0.016) = 3.16 MB (4.3 us)
        # Bwd: dO(4.194)+dQ(4.194)+dLK(1.049)+dSK(0.524) = 9.96 MB (+ re-reads if evicted, unique total e2e = 22.15 MB -> 30.1 us; per-phase sum = 52.3 us)
        t_sol_e2e_unique = (12.19 + 3.16 + 9.96) / DRAM_READ_BW_GBS * 1000.0
        print(
            f"3) Full FWD+MAP+BWD E2E:               stock={st_e_avg:.1f}us (med {st_e_med:.1f}us) -> "
            f"opt={opt_e_avg:.1f}us (med {opt_e_med:.1f}us) [{st_e_avg/opt_e_avg:.2f}x] | "
            f"38-layer saving={(st_e_avg-opt_e_avg)*38/1000:.2f}ms/step",
            flush=True,
        )

        # Kineto device kernel breakdown of opt_bwd_direct and stock_bwd_direct
        st_rows = kineto_breakdown(stock_bwd_direct)
        opt_rows = kineto_breakdown(opt_bwd_direct)
        st_k_sum = sum(r[0] for r in st_rows)
        opt_k_sum = sum(r[0] for r in opt_rows)
        st_dq_dsk = sum(r[0] for r in st_rows if "_gather_attn_bwd_dq" in r[2] or "_gather_attn_bwd_dsparse_kv" in r[2])
        opt_dq_dsk = sum(
            r[0] for r in opt_rows
            if any(k in r[2] for k in ("_bwd_sparse_tc", "_edge_dk_reduce", "_reduce_hot_only", "_bwd_dq_local_tma"))
        )
        t_sol_dq_dsk = 22.166 / DRAM_READ_BW_GBS * 1000.0  # 30.09 us
        print(
            f"   Kineto BWD device kernel sum: stock={st_k_sum:.1f}us -> opt={opt_k_sum:.1f}us [{st_k_sum/opt_k_sum:.2f}x], "
            f"SOL%(bwd)={t_sol_bwd/opt_k_sum*100:.1f}%",
            flush=True,
        )
        print(
            f"   Kineto (bwd_dq + bwd_dsparse_kv): stock={st_dq_dsk:.1f}us -> opt={opt_dq_dsk:.1f}us "
            f"[{st_dq_dsk/opt_dq_dsk:.2f}x], T_SOL={t_sol_dq_dsk:.2f}us, SOL%={t_sol_dq_dsk/opt_dq_dsk*100:.1f}%",
            flush=True,
        )
        for us, cnt, name in opt_rows:
            print(f"      opt_bwd {us:6.1f} us ({cnt:2d}x)  {name[:78]}", flush=True)


def main():
    print("=== Numerical Accuracy Suite ===", flush=True)
    check_accuracy_case("base40_uniform", B=1, H=4, S=8192, N=4096, D=64, TOPK=32, WIN=128, share_kv=True, skewed=False)
    check_accuracy_case("base40_skewed", B=1, H=4, S=8192, N=4096, D=64, TOPK=32, WIN=128, share_kv=True, skewed=True)
    check_accuracy_case("window_only_K0", B=1, H=4, S=8192, N=0, D=64, TOPK=0, WIN=128, share_kv=True)
    check_accuracy_case("sparse_only_W0", B=1, H=4, S=2048, N=1024, D=64, TOPK=32, WIN=0, share_kv=True)
    check_accuracy_case("dense_no_cu_oob", B=1, H=4, S=2048, N=1024, D=64, TOPK=32, WIN=128, share_kv=True, packed=False)
    check_accuracy_case("all_invalid_neg1", B=1, H=4, S=1024, N=512, D=64, TOPK=32, WIN=128, share_kv=True, all_invalid=True)
    check_accuracy_case("unshared_kv_H4", B=1, H=4, S=2048, N=1024, D=64, TOPK=32, WIN=128, share_kv=False, skewed=True)
    check_accuracy_case("B2_H8_D128_K48", B=2, H=8, S=512, N=256, D=128, TOPK=48, WIN=64, share_kv=True, packed=False)
    check_accuracy_case("H12_D64_K32", B=1, H=12, S=1024, N=512, D=64, TOPK=32, WIN=128, share_kv=True, packed=True)
    check_accuracy_case("nonpow2_D48", B=1, H=4, S=512, N=256, D=48, TOPK=24, WIN=64, share_kv=True, packed=True)

    check_cuda_graph_and_30x()
    run_benchmarks()
    print("\nALL_ATTN_SM120_TESTS_PASS", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Benchmark DeepGEMM SM120 BF16 kernels against PyTorch/cuBLAS on RTX PRO 4500.

Run inside the h3c pod with DeepGEMM nv_dev built/installed (see
results/optimization_8gpu/deepseek_kernels/README.md).
"""
import torch, deep_gemm

def bench(fn, warm=5, iters=50):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e)/iters

print('=== dense BF16 GEMM (NT: A[M,K] @ B[N,K].T -> D[M,N])')
for M,N,K in [(65536,256,256),(65536,512,256),(65536,4096,128),(65536,256,2048),(8192,8192,8192)]:
    a=torch.randn((M,K),device='cuda',dtype=torch.bfloat16)
    b=torch.randn((N,K),device='cuda',dtype=torch.bfloat16)
    d=torch.empty((M,N),device='cuda',dtype=torch.bfloat16)
    deep_gemm.bf16_gemm_nt(a,b,d); torch.cuda.synchronize()
    md=(d.float()-(a.float()@b.float().T)).abs().max().item()
    td=bench(lambda: deep_gemm.bf16_gemm_nt(a,b,d))
    tt=bench(lambda: torch.matmul(a,b.T))
    flops=2*M*N*K/1e9
    print(f'M={M} N={N} K={K}: dg={td:.3f}ms ({flops/td:.1f} TF) torch={tt:.3f}ms ({flops/tt:.1f} TF) speedup={tt/td:.2f}x maxdiff={md:.3g}')

print('=== grouped BF16 GEMM (groups=4, R=196608, K=256)')
G=4; R=196608; K=256; align=128
counts=[R//G]*G
offs=torch.tensor(counts,device='cuda',dtype=torch.int32).cumsum(0,dtype=torch.int32)
a_tight=torch.randn((R,K),device='cuda',dtype=torch.bfloat16)
starts=[]; cur=0
for c in counts:
    starts.append(cur); cur += (c+align-1)//align*align
Mpad=cur
labels=torch.full((Mpad,),-1,device='cuda',dtype=torch.int32)
a_pad=torch.zeros((Mpad,K),device='cuda',dtype=torch.bfloat16)
for g,(st,c) in enumerate(zip(starts,counts)):
    labels[st:st+c]=g
    a_pad[st:st+c]=a_tight[sum(counts[:g]):sum(counts[:g])+c]
deep_gemm.set_mk_alignment_for_contiguous_layout(align)
for N in [512,256]:
    b=torch.randn((G,N,K),device='cuda',dtype=torch.bfloat16)
    d_pad=torch.empty((Mpad,N),device='cuda',dtype=torch.bfloat16)
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a_pad,b,d_pad,labels,use_psum_layout=False,ensure_zero_padding=False); torch.cuda.synchronize()
    ref0=a_pad[:counts[0]].float()@b[0].float().T
    md=(d_pad[:counts[0]].float()-ref0).abs().max().item()
    td=bench(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a_pad,b,d_pad,labels,use_psum_layout=False,ensure_zero_padding=False))
    tt=bench(lambda: torch._grouped_mm(a_tight,b.transpose(-2,-1),offs=offs))
    flops=2*R*N*K/1e9
    print(f'grouped N={N} K=256: dg={td:.3f}ms ({flops/td:.1f} TF) torch._grouped_mm={tt:.3f}ms ({flops/tt:.1f} TF) speedup={tt/td:.2f}x maxdiff={md:.3g}')

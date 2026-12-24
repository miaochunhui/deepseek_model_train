import torch,time
import deep_gemm
from tile_kernels.mhc.norm_fn_kernel import default_n_splits, mhc_reduce_partials_and_rmsnorm_fwd, mhc_reduce_partials_and_rmsnorm_bwd
from tile_kernels.mhc.pre_split_mixes_kernel import mhc_pre_split_mixes_fwd, mhc_pre_split_mixes_bwd
from tile_kernels.mhc.sinkhorn_kernel import mhc_sinkhorn_fwd, mhc_sinkhorn_bwd
from tile_kernels.mhc.pre_apply_mix_kernel import mhc_pre_apply_mix_fwd, mhc_pre_apply_mix_bwd
from tile_kernels.mhc.post_kernel import mhc_post_fwd, mhc_post_bwd
T=65536; M=4; D=256; K=1024; N=24; splits=16
torch.manual_seed(0)
x=torch.randn((T,M,D),device='cuda',dtype=torch.bfloat16)
hc_fn=torch.randn((N,K),device='cuda',dtype=torch.float32)*0.02
scale=torch.randn(3,device='cuda',dtype=torch.float32)*0.1+2.0
base=torch.randn((N,),device='cuda',dtype=torch.float32)*0.1
gy=torch.randn((T,D),device='cuda',dtype=torch.bfloat16)
gpost=torch.randn((T,M),device='cuda',dtype=torch.float32)
gcomb=torch.randn((T,M,M),device='cuda',dtype=torch.float32)
d=torch.empty((splits,T,N),device='cuda',dtype=torch.float32); s=torch.empty((splits,T),device='cuda',dtype=torch.float32)
out_mul=torch.empty((T,1,N),device='cuda',dtype=torch.float32); sqrsum=torch.empty((T,1),device='cuda',dtype=torch.float32); mixes=torch.empty((T,N),device='cuda',dtype=torch.float32)
pre=torch.empty((T,M),device='cuda',dtype=torch.float32); post=torch.empty((T,M),device='cuda',dtype=torch.float32); comb_pre=torch.empty((T,M*M),device='cuda',dtype=torch.float32); comb=torch.empty_like(comb_pre); y=torch.empty((T,D),device='cuda',dtype=x.dtype)
# run fwd once to fill
deep_gemm.tf32_hc_prenorm_gemm(x.view(T,K),hc_fn,d,s,num_splits=splits)
mhc_reduce_partials_and_rmsnorm_fwd(d.view(splits,T,1,N),s.view(splits,T,1),out_mul,sqrsum,mixes,K,1e-6,splits)
mhc_pre_split_mixes_fwd(mixes,scale,base,pre,post,comb_pre,2.0,1e-6)
mhc_sinkhorn_fwd(comb_pre.view(T,M,M),comb.view(T,M,M),20,1e-6)
mhc_pre_apply_mix_fwd(x,pre,y)
# backward intermediate tensors
x_grad=torch.zeros_like(x); d_mixes=torch.empty_like(mixes); d_scale=torch.empty_like(scale); d_base=torch.empty_like(base)
d_out_mul=torch.empty_like(out_mul); d_sqrsum=torch.empty_like(sqrsum); d_comb_pre=torch.empty_like(comb_pre); d_comb=torch.randn((T,M,M),device='cuda',dtype=torch.float32)
x_float=x.view(T,K).float()
def bench(name,fn,n=50):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); print(f'{name:24s} {(time.perf_counter()-t)/n*1000:.3f} ms',flush=True)
bench('dg_prenorm_fwd',lambda: deep_gemm.tf32_hc_prenorm_gemm(x.view(T,K),hc_fn,d,s,num_splits=splits))
bench('reduce_fwd',lambda: mhc_reduce_partials_and_rmsnorm_fwd(d.view(splits,T,1,N),s.view(splits,T,1),out_mul,sqrsum,mixes,K,1e-6,splits))
bench('split_fwd',lambda: mhc_pre_split_mixes_fwd(mixes,scale,base,pre,post,comb_pre,2.0,1e-6))
bench('sinkhorn_fwd',lambda: mhc_sinkhorn_fwd(comb_pre.view(T,M,M),comb.view(T,M,M),20,1e-6))
bench('apply_fwd',lambda: mhc_pre_apply_mix_fwd(x,pre,y))
bench('apply_bwd',lambda: mhc_pre_apply_mix_bwd(gy,x,pre,x_grad))
bench('sinkhorn_bwd',lambda: mhc_sinkhorn_bwd(d_comb,comb_pre.view(T,M,M),d_comb_pre.view(T,M,M),20,1e-6))
bench('split_bwd',lambda: mhc_pre_split_mixes_bwd(gpost,gpost,d_comb_pre,mixes,post,scale,base,d_mixes,d_scale,d_base,mhc_post_mult_value=2.0))
bench('reduce_bwd',lambda: mhc_reduce_partials_and_rmsnorm_bwd(d_mixes,out_mul,sqrsum,d_out_mul,d_sqrsum,rms_group_size=K,rms_eps=1e-6))
bench('x_float_cast',lambda: x.view(T,K).float())
d_out_mul2=d_out_mul.view(T,N)
bench('mm_dx',lambda: torch.matmul(d_out_mul2,hc_fn))
d_x=torch.matmul(d_out_mul2,hc_fn)
bench('addcmul',lambda: d_x.addcmul_(torch.ones((T,1),device='cuda'),x_float))
bench('mm_dfn',lambda: torch.matmul(d_out_mul2.t(),x_float))
xg=x_grad.float()
bench('xg_cast_add',lambda: (x_grad.float()+d_x.view(T,M,D)).to(x.dtype))
print('tf32',torch.backends.cuda.matmul.allow_tf32)

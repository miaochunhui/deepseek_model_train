import torch,time
import deep_gemm
from tile_kernels.mhc.norm_fn_kernel import default_n_splits, mhc_reduce_partials_and_rmsnorm_fwd, mhc_reduce_partials_and_rmsnorm_bwd
from tile_kernels.mhc.pre_split_mixes_kernel import mhc_pre_split_mixes_fwd, mhc_pre_split_mixes_bwd
from tile_kernels.mhc.sinkhorn_kernel import mhc_sinkhorn_fwd, mhc_sinkhorn_bwd
from tile_kernels.mhc.pre_apply_mix_kernel import mhc_pre_apply_mix_fwd, mhc_pre_apply_mix_bwd
from tile_kernels.mhc.post_kernel import mhc_post_fwd, mhc_post_bwd
from torchtitan.models.deepseek_v4 import mhc as titan_mhc

class HcPreTK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, hc_fn, hc_scale, hc_base):
        T,M,D=x.shape; K=M*D; N=(2+M)*M; splits=default_n_splits(K)
        xf=x.view(T,K)
        d=torch.empty((splits,T,N),device=x.device,dtype=torch.float32)
        s=torch.empty((splits,T),device=x.device,dtype=torch.float32)
        deep_gemm.tf32_hc_prenorm_gemm(xf,hc_fn,d,s,num_splits=splits)
        out_mul=torch.empty((T,1,N),device=x.device,dtype=torch.float32)
        sqrsum=torch.empty((T,1),device=x.device,dtype=torch.float32)
        mixes=torch.empty((T,N),device=x.device,dtype=torch.float32)
        mhc_reduce_partials_and_rmsnorm_fwd(d.view(splits,T,1,N),s.view(splits,T,1),out_mul,sqrsum,mixes,rms_group_size=K,rms_eps=1e-6,n_splits=splits)
        pre=torch.empty((T,M),device=x.device,dtype=torch.float32)
        post=torch.empty((T,M),device=x.device,dtype=torch.float32)
        comb_pre=torch.empty((T,M*M),device=x.device,dtype=torch.float32)
        mhc_pre_split_mixes_fwd(mixes,hc_scale,hc_base,pre,post,comb_pre,2.0,1e-6)
        comb=torch.empty_like(comb_pre)
        mhc_sinkhorn_fwd(comb_pre.view(T,M,M),comb.view(T,M,M),20,1e-6)
        y=torch.empty((T,D),device=x.device,dtype=x.dtype)
        mhc_pre_apply_mix_fwd(x,pre,y)
        ctx.save_for_backward(x,hc_fn,hc_scale,hc_base,out_mul,sqrsum,mixes,pre,post,comb_pre)
        return y, post, comb.view(T,M,M)
    @staticmethod
    def backward(ctx, grad_y, grad_post, grad_comb):
        x,hc_fn,scale,base,out_mul,sqrsum,mixes,pre,post,comb_pre=ctx.saved_tensors
        T,M,D=x.shape; K=M*D; N=(2+M)*M
        x_grad=torch.zeros_like(x)
        d_pre=mhc_pre_apply_mix_bwd(grad_y.contiguous(),x,pre,x_grad)
        if grad_comb is None: grad_comb=torch.zeros_like(comb_pre).view(T,M,M)
        d_comb_pre=torch.empty_like(comb_pre)
        mhc_sinkhorn_bwd(grad_comb.contiguous().view(T,M,M),comb_pre.view(T,M,M),d_comb_pre.view(T,M,M),20,1e-6)
        if grad_post is None: grad_post=torch.zeros((T,M),device=x.device,dtype=torch.float32)
        d_mixes=torch.empty_like(mixes)
        d_scale=torch.empty_like(scale)
        d_base=torch.empty_like(base)
        mhc_pre_split_mixes_bwd(d_pre.contiguous(),grad_post.contiguous(),d_comb_pre,mixes,post,scale,base,d_mixes,d_scale,d_base,mhc_post_mult_value=2.0)
        d_out_mul=torch.empty_like(out_mul); d_sqrsum=torch.empty_like(sqrsum)
        mhc_reduce_partials_and_rmsnorm_bwd(d_mixes,out_mul,sqrsum,d_out_mul,d_sqrsum,rms_group_size=K,rms_eps=1e-6)
        d_out_mul2=d_out_mul.view(T,N)
        x_float=x.view(T,K).float()
        d_x_float=torch.matmul(d_out_mul2,hc_fn)
        d_x_float.addcmul_((2.0*d_sqrsum.view(T,1)).float(),x_float)
        d_fn=torch.matmul(d_out_mul2.t(),x_float)
        x_grad=(x_grad.float()+d_x_float.view(T,M,D)).to(x.dtype)
        return x_grad,d_fn,d_scale,d_base

class HcPostTK(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,residual,post,comb):
        T,D=x.shape; M=residual.shape[1]
        x4=x.view(1,T,D); r4=residual.view(1,T,M,D); p4=post.view(1,T,M,1); c4=comb.view(1,T,M,M)
        out=mhc_post_fwd(x4,r4,p4,c4)
        ctx.save_for_backward(x4,r4,p4,c4)
        return out.view(T,M,D)
    @staticmethod
    def backward(ctx,grad_out):
        x4,r4,p4,c4=ctx.saved_tensors
        T=x4.shape[1]; M=r4.shape[2]; D=r4.shape[3]
        gx,gr,gp,gc=mhc_post_bwd(x4,r4,p4,c4,grad_out.contiguous().view(1,T,M,D))
        return gx.view(T,D),gr.view(T,M,D),gp.view(T,M),gc.view(T,M,M)

def ref_hcpre(x,hc_fn,scale,base):
    # exact TorchTitan HcPre math using module
    mod=titan_mhc.HcPre.Config(hc_mult=4,dim=256,sinkhorn_iters=20,eps=1e-6,norm_eps=1e-6).build().cuda()
    with torch.no_grad():
        mod.hc_fn.copy_(hc_fn); mod.hc_base.copy_(base); mod.hc_scale.copy_(scale)
    return mod(x)

T=65536; M=4; D=256; K=M*D; N=(2+M)*M
torch.manual_seed(0)
x=torch.randn((T,M,D),device='cuda',dtype=torch.bfloat16)
hc_fn=torch.randn((N,K),device='cuda',dtype=torch.float32)*0.02
scale=torch.randn(3,device='cuda',dtype=torch.float32)*0.1+2.0
base=torch.randn((N,),device='cuda',dtype=torch.float32)*0.1
gy=torch.randn((T,D),device='cuda',dtype=torch.bfloat16)
gpost=torch.randn((T,M),device='cuda',dtype=torch.float32)
gcomb=torch.randn((T,M,M),device='cuda',dtype=torch.float32)
# reference using TorchTitan HcPre module parameters
ref=titan_mhc.HcPre.Config(hc_mult=M,dim=D,sinkhorn_iters=20,eps=1e-6,norm_eps=1e-6).build().cuda()
with torch.no_grad(): ref.hc_fn.copy_(hc_fn); ref.hc_base.copy_(base); ref.hc_scale.copy_(scale)
xr=x.clone().requires_grad_(); ref.hc_fn.grad=None; ref.hc_base.grad=None; ref.hc_scale.grad=None
yr,postr,combr=ref(xr)
loss=(yr.float()*gy.float()).sum()+(postr*gpost).sum()+(combr*gcomb).sum()
loss.backward()
# TK
xt=x.clone().requires_grad_(); fnt=hc_fn.clone().requires_grad_(); sct=scale.clone().requires_grad_(); bat=base.clone().requires_grad_()
yt,postt,combt=HcPreTK.apply(xt,fnt,sct,bat)
losst=(yt.float()*gy.float()).sum()+(postt*gpost).sum()+(combt*gcomb).sum()
losst.backward()
torch.cuda.synchronize()
print('fwd y', (yt.float()-yr.float()).abs().max().item(), 'post',(postt-postr).abs().max().item(),'comb',(combt-combr).abs().max().item())
for name,a,b in [('dx',xt.grad,xr.grad),('dfn',fnt.grad,ref.hc_fn.grad),('dscale',sct.grad,ref.hc_scale.grad),('dbase',bat.grad,ref.hc_base.grad)]:
    d=(a.float()-b.float()).abs()
    print(name,'maxdiff',d.max().item(),'meandiff',d.mean().item(),'rel',(d.mean()/b.float().abs().mean()).item())
# timings
pre=HcPostTK
def run_tk_pre():
    xt.grad=None; fnt.grad=None; sct.grad=None; bat.grad=None
    y,p,c=HcPreTK.apply(xt,fnt,sct,bat)
    (y.float()*gy.float()).sum().add((p*gpost).sum()).add((c*gcomb).sum()).backward()
def run_ref_pre():
    xr.grad=None; ref.hc_fn.grad=None; ref.hc_base.grad=None; ref.hc_scale.grad=None
    y,p,c=ref(xr)
    (y.float()*gy.float()).sum().add((p*gpost).sum()).add((c*gcomb).sum()).backward()
for fn,name in [(run_ref_pre,'ref HcPre'),(run_tk_pre,'TK HcPre')]:
    for _ in range(3): fn()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(20): fn()
    torch.cuda.synchronize(); print(name,'fwd+bwd ms',round((time.perf_counter()-t)/20*1000,3))
# HcPost test
x2=torch.randn((T,D),device='cuda',dtype=torch.bfloat16)
res=torch.randn((T,M,D),device='cuda',dtype=torch.bfloat16)
post=torch.rand((T,M),device='cuda',dtype=torch.float32)
comb=torch.softmax(torch.randn((T,M,M),device='cuda',dtype=torch.float32),-1)
og=torch.randn((T,M,D),device='cuda',dtype=torch.bfloat16)
post_mod=titan_mhc.HcPost.Config().build().cuda()
xr2=x2.clone().requires_grad_(); rr=res.clone().requires_grad_(); pr=post.clone().requires_grad_(); cr=comb.clone().requires_grad_()
o=post_mod(xr2,rr,pr,cr); (o.float()*og.float()).sum().backward()
xt2=x2.clone().requires_grad_(); rt=res.clone().requires_grad_(); pt=post.clone().requires_grad_(); ct=comb.clone().requires_grad_()
ot=HcPostTK.apply(xt2,rt,pt,ct); (ot.float()*og.float()).sum().backward()
torch.cuda.synchronize()
print('post fwd', (ot.float()-o.float()).abs().max().item())
for name,a,b in [('dx',xt2.grad,xr2.grad),('dres',rt.grad,rr.grad),('dpost',pt.grad,pr.grad),('dcomb',ct.grad,cr.grad)]:
    d=(a.float()-b.float()).abs(); print('post',name,'maxdiff',d.max().item())
def run_ref_post():
    xr2.grad=None; rr.grad=None; pr.grad=None; cr.grad=None
    o=post_mod(xr2,rr,pr,cr); (o.float()*og.float()).sum().backward()
def run_tk_post():
    xt2.grad=None; rt.grad=None; pt.grad=None; ct.grad=None
    ot=HcPostTK.apply(xt2,rt,pt,ct); (ot.float()*og.float()).sum().backward()
for fn,name in [(run_ref_post,'ref HcPost'),(run_tk_post,'TK HcPost')]:
    for _ in range(3): fn()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(30): fn()
    torch.cuda.synchronize(); print(name,'fwd+bwd ms',round((time.perf_counter()-t)/30*1000,3))

import torch,time
import pathlib
exec(pathlib.Path(__file__).with_name('bench_tilekernels_mhc.py').read_text().split('T=65536;')[0])
T=65536; M=4; D=256; K=M*D; N=(2+M)*M
torch.manual_seed(0)
x=torch.randn((T,M,D),device='cuda',dtype=torch.bfloat16)
hc_fn=torch.randn((N,K),device='cuda',dtype=torch.float32)*0.02
scale=torch.randn(3,device='cuda',dtype=torch.float32)*0.1+2.0
base=torch.randn((N,),device='cuda',dtype=torch.float32)*0.1
gy=torch.randn((T,D),device='cuda',dtype=torch.bfloat16)
gpost=torch.randn((T,M),device='cuda',dtype=torch.float32)
gcomb=torch.randn((T,M,M),device='cuda',dtype=torch.float32)
ref=titan_mhc.HcPre.Config(hc_mult=M,dim=D,sinkhorn_iters=20,eps=1e-6,norm_eps=1e-6).build().cuda()
with torch.no_grad(): ref.hc_fn.copy_(hc_fn); ref.hc_base.copy_(base); ref.hc_scale.copy_(scale)
# compile like recipe
ref2=titan_mhc.HcPre.Config(hc_mult=M,dim=D,sinkhorn_iters=20,eps=1e-6,norm_eps=1e-6).build().cuda()
with torch.no_grad(): ref2.hc_fn.copy_(hc_fn); ref2.hc_base.copy_(base); ref2.hc_scale.copy_(scale)
ref2.forward=torch.compile(ref2.forward,fullgraph=True)
# note HcPre module has sinkhorn submodule; compile only pre.forward like recipe compiles sinkhorn separately
ref2.sinkhorn.forward=torch.compile(ref2.sinkhorn.forward,fullgraph=True)
xt=x.clone().requires_grad_(); fnt=hc_fn.clone().requires_grad_(); sct=scale.clone().requires_grad_(); bat=base.clone().requires_grad_()
xr=x.clone().requires_grad_()
def timeit(fn,n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/n*1000
def run_ref():
    xr.grad=None; ref.hc_fn.grad=None; ref.hc_base.grad=None; ref.hc_scale.grad=None
    y,p,c=ref(xr); torch.autograd.backward([y,p,c],[gy,gpost,gcomb])
def run_refc():
    xr.grad=None; ref2.hc_fn.grad=None; ref2.hc_base.grad=None; ref2.hc_scale.grad=None
    y,p,c=ref2(xr); torch.autograd.backward([y,p,c],[gy,gpost,gcomb])
def run_tk():
    xt.grad=None; fnt.grad=None; sct.grad=None; bat.grad=None
    y,p,c=HcPreTK.apply(xt,fnt,sct,bat); torch.autograd.backward([y,p,c],[gy,gpost,gcomb])
print('ref HcPre fwd+bwd ms',round(timeit(run_ref),3))
print('refcompiled HcPre fwd+bwd ms',round(timeit(run_refc),3))
print('TK HcPre fwd+bwd ms',round(timeit(run_tk),3))
# HcPost
x2=torch.randn((T,D),device='cuda',dtype=torch.bfloat16)
res=torch.randn((T,M,D),device='cuda',dtype=torch.bfloat16)
post=torch.rand((T,M),device='cuda',dtype=torch.float32)
comb=torch.softmax(torch.randn((T,M,M),device='cuda',dtype=torch.float32),-1)
og=torch.randn((T,M,D),device='cuda',dtype=torch.bfloat16)
post_mod=titan_mhc.HcPost.Config().build().cuda()
post_mod2=titan_mhc.HcPost.Config().build().cuda(); post_mod2.forward=torch.compile(post_mod2.forward,fullgraph=True)
xr2=x2.clone().requires_grad_(); rr=res.clone().requires_grad_(); pr=post.clone().requires_grad_(); cr=comb.clone().requires_grad_()
xt2=x2.clone().requires_grad_(); rt=res.clone().requires_grad_(); pt=post.clone().requires_grad_(); ct=comb.clone().requires_grad_()
def run_pref():
    xr2.grad=None; rr.grad=None; pr.grad=None; cr.grad=None
    o=post_mod(xr2,rr,pr,cr); torch.autograd.backward([o],[og])
def run_prefc():
    xr2.grad=None; rr.grad=None; pr.grad=None; cr.grad=None
    o=post_mod2(xr2,rr,pr,cr); torch.autograd.backward([o],[og])
def run_ptk():
    xt2.grad=None; rt.grad=None; pt.grad=None; ct.grad=None
    o=HcPostTK.apply(xt2,rt,pt,ct); torch.autograd.backward([o],[og])
print('ref HcPost fwd+bwd ms',round(timeit(run_pref,30),3))
print('refcompiled HcPost fwd+bwd ms',round(timeit(run_prefc,30),3))
print('TK HcPost fwd+bwd ms',round(timeit(run_ptk,30),3))

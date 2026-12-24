# Small networks whose work is per Pokémon (remembered between positions), with a light part per position.
import torch,torch.nn as nn,torch.nn.functional as F,numpy as np
class Small(nn.Module):
    def __init__(s,kind,w=256,d=128,layers=1,v=None):
        super().__init__(); s.kind,s.d=kind,d; v=v or dict(species=2000,items=1000,abilities=600,moves=1200)
        s.sp,s.it,s.ab,s.mo=nn.Embedding(v['species'],48),nn.Embedding(v['items'],24),nn.Embedding(v['abilities'],24),nn.Embedding(v['moves'],32)
        s.mv=nn.Sequential(nn.Linear(32+153+19,64),nn.ReLU(),nn.Linear(64,48)); s.mon=nn.Sequential(nn.Linear(48+24+24+129+20+192+2,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,d))
        s.field=nn.Sequential(nn.Linear(94,64),nn.ReLU(),nn.Linear(64,d))
        if kind=='sum': s.out=nn.Sequential(nn.Linear(3*d,128),nn.ReLU(),nn.Linear(128,32),nn.ReLU(),nn.Linear(32,1))
        else:
            s.q=nn.Parameter(torch.randn(1,1,d)*.02); s.n1=nn.ModuleList(nn.RMSNorm(d) for _ in range(layers)); s.n2=nn.ModuleList(nn.RMSNorm(d) for _ in range(layers))
            s.qkv=nn.ModuleList(nn.Linear(d,3*d) for _ in range(layers)); s.pr=nn.ModuleList(nn.Linear(d,d) for _ in range(layers)); s.ff=nn.ModuleList(nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d)) for _ in range(layers)); s.out=nn.Sequential(nn.RMSNorm(d),nn.Linear(d,64),nn.GELU(),nn.Linear(64,1))
    def mons(s,sp,it,ab,mo,mx,vx,ex,dx,side):  # rows of Pokémon -> their vectors: the part to remember
        m=s.mv(torch.cat([s.mo(mo),vx,dx],-1)).flatten(-2); return s.mon(torch.cat([s.sp(sp),s.it(it),s.ab(ab),mx,ex,m,side],-1))
    def mix(s,t,present,f):  # t [B,12,d]
        f=s.field(f)
        if s.kind=='sum':
            t=F.relu(t)*present[...,None]; return s.out(torch.cat([t[:,:6].sum(1),t[:,6:].sum(1),F.relu(f)],-1)).squeeze(-1)
        x=torch.cat([s.q.expand(len(t),-1,-1),t*present[...,None],f[:,None]],1); B,N,D=x.shape; ok=torch.ones(B,N,dtype=torch.bool,device=x.device); ok[:,1:13]=present; ok=ok[:,None,None]
        for i in range(len(s.ff)):
            q,k,v=s.qkv[i](s.n1[i](x)).view(B,N,3,4,D//4).permute(2,0,3,1,4); x=x+s.pr[i](F.scaled_dot_product_attention(q,k,v,attn_mask=ok).transpose(1,2).reshape(B,N,D)); x=x+s.ff[i](s.n2[i](x))
        return s.out(x[:,0]).squeeze(-1)
    def forward(s,o):
        B=len(o['species']); side=torch.zeros(B,12,2); side[:,:6,0]=1; side[:,6:,1]=1
        return s.mix(s.mons(o['species'],o['items'],o['abilities'],o['moves'],o['mon_x'],o['move_x'],o['est_x'],o['dmg_x'],side),o['present'].bool(),o['field_x'])
def to(x,i=None):
    return {k:torch.as_tensor((v if i is None else v[i]).astype(np.float32 if v.dtype.kind=='f' else np.int64)) for k,v in x.items() if k in ('species','items','abilities','moves','mon_x','move_x','field_x','present','est_x','dmg_x')}

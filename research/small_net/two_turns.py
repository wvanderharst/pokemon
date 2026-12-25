# the search two turns ahead: the first as scan_many, then for every position after it K x K answers, judged by `leaf`
import sys,copy,time; sys.path[:0]=['/home/user/pokemon','/tmp/claude-0/s/988754756702/scratchpad']; from nnet import *
from vgcbot import fast as fastobs, belief as B, mixed, counted, sim
from vgcbot.counted import rust_search,regret_matching
from vgcbot.punish import _add,scan_many
from vgcbot.search import expand
from vgcbot.sim import ROLES
S='/tmp/claude-0/s/988754756702/scratchpad/'; MK=('species','items','abilities','moves','mon_x','move_x','est_x','dmg_x'); SIDE=torch.zeros(12,2); SIDE[:6,0]=1; SIDE[6:,1]=1; H=np.random.default_rng(0).integers(1,2**62,20000,dtype=np.uint64)
def small_leaf(path):
    ck=torch.load(path,weights_only=True); sm=Small(*ck['a']); sm.load_state_dict(ck['s']); sm.eval()
    def f(x):
        n=len(x['species']); al=np.concatenate([np.ascontiguousarray(x[k]).view(np.uint8).reshape(n*12,-1) for k in MK]+[np.tile(np.repeat([0,1],6),n).astype(np.uint8)[:,None]],1); al=np.pad(al,((0,0),(0,-al.shape[1]%8)))
        key=(np.ascontiguousarray(al).view(np.uint64)*H[:al.shape[1]//8]).sum(1,dtype=np.uint64); _,first,inv=np.unique(key,return_index=True,return_inverse=True)
        r=lambda k:torch.as_tensor(x[k].reshape((n*12,)+x[k].shape[2:])[first].astype(np.float32 if x[k].dtype.kind=='f' else np.int64))
        with torch.inference_mode():
            v=sm.mons(*[r(k) for k in ('species','items','abilities','moves','mon_x','move_x','est_x','dmg_x')],SIDE[torch.as_tensor(first%12)])
            return torch.sigmoid(sm.mix(v[torch.as_tensor(inv.reshape(n,12))],torch.as_tensor(x['present']).bool(),torch.as_tensor(x['field_x'].astype(np.float32)))).tolist()
    return f
def judge(s,leaf):
    b=s.values(both=True); v=np.array(leaf(b) if b is not None else []).reshape(-1,2); return iter(((v[:,0]+1-v[:,1])/2).tolist())
def scan2(cn,jobs,leaf,K=3,T=None):
    if not jobs: return []
    t0=time.time(); s=rust_search(cn.batcher,lambda s:[_add(s,n,o,t,count=False,average=True) for n,o,t in jobs],cn.threads); cn.copies+=s.copies; L=s.leaves(); out=[np.full((len(o),len(t)),np.nan) for _,o,t in jobs]; deep=[]
    par=[jobs[k][0] for k,_,_,_,r in L if r is None]
    for n,(b,*bel) in zip(par,s.battles()):
        m=copy.copy(n.m); m.b,m.need,m.retries,m.planned=b,[False,False],[0,0],{}; m.trackers={k:B.FastTracker(ROLES[k],x) for k,x in enumerate(bel)}; deep.append(cn._node(m,n.side,n.seed))
    t1=time.time(); e=expand(cn.batcher,[o for n in deep for o in (n.obs,n.opp_obs)],K) if deep else []; t2=time.time(); dj=[(n,e[2*i][0],e[2*i+1][0]) for i,n in enumerate(deep)]; vals=[]
    if dj:
        s2=rust_search(cn.batcher,lambda s:[_add(s,n,o,t,count=False,average=True) for n,o,t in dj],cn.threads); cn.copies+=s2.copies; t3=time.time(); v=judge(s2,leaf); t4=time.time(); tb=[np.full((len(o),len(t)),np.nan) for _,o,t in dj]
        for k,c,o,_,r in s2.leaves(): r=next(v) if r is None else r; tb[k][c,o]=r if r>=0 else np.nan
        for i,t in enumerate(tb):
            t=t[~np.isnan(t).all(1)][:,~np.isnan(t).all(0)]
            if not t.size: vals.append(np.nan); continue
            t=np.where(np.isnan(t),np.nanmean(t),t); x,y=regret_matching(t,200); vals.append(float(np.asarray(x)@t@np.asarray(y)))
        if T is not None: T+=[t1-t0,t2-t1,t3-t2,t4-t3,time.time()-t4]
    it=iter(vals)
    for k,c,o,_,r in L:
        r=next(it) if r is None else r
        if r>=0: out[k][c,o]=r
    return out

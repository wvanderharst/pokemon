# the same searches judged by the big and by a small network: python nntest.py <small.pt> <seed> <seconds>
import sys,time,random; sys.path[:0]=['/home/user/pokemon','/tmp/claude-0/s/988754756702/scratchpad']; from nnet import *; torch.set_num_threads(1)
from vgcbot import sim, mixed
from vgcbot.batcher import InferenceBatcher,distinct
from vgcbot.model import load_checkpoint
from vgcbot.teams import load_pool
S='/tmp/claude-0/s/988754756702/scratchpad/'; ck=torch.load(S+'nn/'+sys.argv[1],weights_only=True); sm=Small(*ck['a']); sm.load_state_dict(ck['s']); sm.eval()
b=InferenceBatcher(load_checkpoint(S+'i1830.pt',torch.device('cpu'))[0].eval()); big=b.run_arrays; a=sim.make_agent('neural',b,name='x'); o=sim.make_agent('neural',b,name='y'); who=['big']; T={'big':0,'small':0}; N={'big':0,'small':0}; M=[0,0]
MK=('species','items','abilities','moves','mon_x','move_x','est_x','dmg_x'); SIDE=torch.zeros(12,2); SIDE[:6,0]=1; SIDE[6:,1]=1
def small(x):  # every different Pokémon once
    n=len(x['species']); parts=[np.ascontiguousarray(x[k]).view(np.uint8).reshape(n*12,-1) for k in MK]+[np.tile(np.repeat([0,1],6),n).astype(np.uint8)[:,None]]; al=np.concatenate(parts,1); h=np.random.default_rng(0).integers(1,2**62,(al.shape[1]+7)//8,dtype=np.uint64)
    al=np.pad(al,((0,0),(0,-al.shape[1]%8))); key=(np.ascontiguousarray(al).view(np.uint64)*h).sum(1,dtype=np.uint64); _,first,inv=np.unique(key,return_index=True,return_inverse=True)
    M[0]+=n*12; M[1]+=len(first); r=lambda k:torch.as_tensor(x[k].reshape((n*12,)+x[k].shape[2:])[first].astype(np.float32 if x[k].dtype.kind=='f' else np.int64)); t0=time.time()
    v=sm.mons(r('species'),r('items'),r('abilities'),r('moves'),r('mon_x'),r('move_x'),r('est_x'),r('dmg_x'),SIDE[torch.as_tensor(first%12)]); t1=time.time()
    y=torch.sigmoid(sm.mix(v[torch.as_tensor(inv.reshape(n,12))],torch.as_tensor(x['present']).bool(),torch.as_tensor(x['field_x'].astype(np.float32)))).tolist(); P[0]+=t1-t0; P[1]+=time.time()-t1; return y
P=[0,0]
def run(k,x):
    if k!='value': return big(k,x)
    t=time.time()
    with torch.inference_mode(): y=big(k,x) if who[0]=='big' else small(x)
    T[who[0]]+=time.time()-t; N[who[0]]+=len(y); return y
b.run_arrays=run
class Two(mixed.Mixed):
    def after(s):
        td=list(s._todo); st=s.rng.getstate(); cs=s.search.__dict__.get('rng'); cst=cs.getstate() if hasattr(cs,'getstate') else None; s._todo=td[:]; who[0]='big'; n=len(s.records); super().after(); A=s.records[n:]
        s.rng.setstate(st); 
        if cst: cs.setstate(cst)
        s._todo=td[:]; who[0]='small'; n=len(s.records); super().after(); B=s.records[n:]; who[0]='big'
        for p,q in zip(A,B):
            if p['table'].shape==q['table'].shape and (p['a1']==q['a1']).all() and (p['a2']==q['a2']).all(): R.append((p['table'].astype(float),q['table'].astype(float),p['prior'],p['target'],q['target']))
            else: bad.append(1)
R=[];bad=[]; teams=sim.usable_teams(load_pool('/home/user/pokemon/data/teams_tournament.packed')); t0=time.time(); seed=int(sys.argv[2])
while time.time()-t0<float(sys.argv[3]):
    seed+=1000; random.seed(seed);np.random.seed(seed);torch.manual_seed(seed); sim.play([sim.Game(a,o)]*8,teams,concurrency=8,seed=seed,hook=Two(a,near=True,play=False,options=6,replies=14,p=.4,seed=seed))
w=lambda x,t:(x@t).min(); worth={'instinct':[],'small':[],'big':[],'top3':[],'corr':[]}
for t,q,pr,xb,xs in R:
    t2=t; worth['instinct'].append(w(pr/pr.sum(),t2)); worth['small'].append(w(xs,t2)); worth['big'].append(w(xb,t2)); k=np.argsort(-xs)[:3]; worth['top3'].append(xb[k].sum()); worth['corr'].append(np.corrcoef((t-t.mean()).ravel(),(q-q.mean()).ravel())[0,1])
print(sys.argv[1],'turns',len(R),'unmatched',len(bad),{k:round(float(np.nanmean(v)),4) for k,v in worth.items()},'| rows/s big %.0f small %.0f | unique mons %.2f | pure: per mon %.1f us, per position %.1f us'%(N['big']/T['big'],N['small']/T['small'],M[1]/M[0],1e6*P[0]/M[1],1e6*P[1]/N['small']),flush=True)

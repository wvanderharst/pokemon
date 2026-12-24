# positions a search asks about, with the big network's win chance: python nncol.py <seed> <seconds> <share kept>
import sys,time,random,numpy as np,torch
sys.path.insert(0,'/home/user/pokemon'); torch.set_num_threads(1)
from vgcbot import sim, mixed
from vgcbot.batcher import InferenceBatcher,distinct
from vgcbot.model import load_checkpoint
from vgcbot.teams import load_pool
S='/tmp/claude-0/s/988754756702/scratchpad/'; seed,secs,share=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); rng=np.random.default_rng(seed)
b=InferenceBatcher(load_checkpoint(S+'i1830.pt',torch.device('cpu'))[0].eval()); a=sim.make_agent('neural',b,name='x'); o=sim.make_agent('neural',b,name='y')
KEYS=('species','items','abilities','moves','mon_x','move_x','field_x','present','own_active_idx','est_x','dmg_x'); X={k:[] for k in KEYS}; Y=[]; run=b.run_arrays; deep=[0]
def r(kind,x):
    y=run(kind,x)
    if kind=='value' and not deep[0]:
        i=np.flatnonzero(rng.random(len(y))<share)
        d=distinct(x); i=i if d is None else np.intersect1d(i,d[0])
        for k in KEYS: X[k].append(x[k][i].astype(np.float16 if x[k].dtype.kind=='f' else np.int16))
        Y.append(np.array(y,np.float32)[i])
    return y
b.run_arrays=r
teams=sim.usable_teams(load_pool('/home/user/pokemon/data/teams_tournament.packed')); t0=time.time(); g=0
while time.time()-t0<secs:
    seed+=1000; random.seed(seed);np.random.seed(seed%2**31);torch.manual_seed(seed)
    sim.play([sim.Game(a,o)]*16,teams,concurrency=16,seed=seed,hook=mixed.Mixed(a,near=True,options=6,replies=14,p=.35,seed=seed)); g+=16
np.savez(S+'nn/d%s.npz'%sys.argv[1],y=np.concatenate(Y),**{k:np.concatenate(v) for k,v in X.items()}); print(sys.argv[1],'games',g,'positions',sum(map(len,Y)))

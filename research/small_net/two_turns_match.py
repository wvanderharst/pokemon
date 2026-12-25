# the pruned search two turns ahead against the one of one turn: python twoplay.py <seed> <seconds> <out>
import sys; sys.path.insert(0,'/tmp/claude-0/s/988754756702/scratchpad'); from two import *; import random,json; torch.set_num_threads(1)
from vgcbot.batcher import InferenceBatcher
from vgcbot.model import load_checkpoint
from vgcbot.teams import load_pool
from vgcbot.abuser import Hooks
leaf=small_leaf(S+'nn/s03.pt'); one=mixed.scan_many; T=[0.,0.,0]; near=mixed.solve_near
def scan(cn,jobs):
    t=time.time(); A=one(cn,jobs); T[0]+=time.time()-t; T[2]+=len(jobs)
    if not getattr(cn,'deep',False): return A
    t=time.time(); todo=[]
    for i,((n,o,th),a) in enumerate(zip(jobs,A)):
        if np.isnan(a).any() or min(a.shape)<2: continue
        p=.6**np.arange(len(o)); x,_=near(a,p); _,y=regret_matching(a,300); rows=list(np.argsort(-(x+.05*p))[:3]); v=a[rows]; cols=list(np.argsort(-(np.asarray(y)+np.maximum(0,.1-(v-v.min(1,keepdims=True))).max(0)))[:4]); todo.append((i,rows,cols,(n,[o[r] for r in rows],[th[c] for c in cols])))
    for (i,rows,cols,_),X in zip(todo,scan2(cn,[q[3] for q in todo],leaf)):
        ix=np.ix_(rows,cols); old=A[i][ix]; new=np.where(np.isnan(X),old,.6*X+.4*old); A[i]+=(new-old).mean(); A[i][ix]=new
    T[1]+=time.time()-t; return A
mixed.scan_many=scan
b=InferenceBatcher(load_checkpoint(S+'i1830.pt',torch.device('cpu'))[0].eval()); a=sim.make_agent('neural',b,name='two'); o=sim.make_agent('neural',b,name='one'); teams=sim.usable_teams(load_pool('/home/user/pokemon/data/teams_tournament.packed')); seed=int(sys.argv[1]); t0=time.time(); F=open(sys.argv[3],'w')
while time.time()-t0<float(sys.argv[2]):
    seed+=1000; random.seed(seed);np.random.seed(seed);torch.manual_seed(seed); A=mixed.Mixed(a,near=True,options=6,replies=14,seed=seed); A.search.deep=True; O=mixed.Mixed(o,near=True,options=6,replies=14,seed=seed+1); r,st=sim.play([sim.Game(a,o)]*8,teams,concurrency=8,seed=seed,hook=Hooks(A,O))
    F.write(json.dumps(dict(score=[x.score for x in r],err=[x.error for x in r if x.error],rej=st.rejected,turns=[A.turns,O.turns],one=T[0]/T[2],two=T[1]/T[2]*2))+'\n'); F.flush()

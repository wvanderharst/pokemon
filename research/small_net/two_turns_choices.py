import sys; sys.path.insert(0,'/tmp/claude-0/s/988754756702/scratchpad'); from two import *; import random; torch.set_num_threads(1)
from vgcbot.batcher import InferenceBatcher
from vgcbot.model import load_checkpoint
from vgcbot.teams import load_pool
b=InferenceBatcher(load_checkpoint(S+'i1830.pt',torch.device('cpu'))[0].eval()); a=sim.make_agent('neural',b,name='x'); o=sim.make_agent('neural',b,name='y'); leaf=small_leaf(S+'nn/s03.pt'); big=lambda x:b.run_arrays('value',x)
R=[]; T=np.zeros(5); C=[0,0,0]; tt=np.zeros(3)
def patched(cn,jobs):
    t=time.time(); A=scan_many(cn,jobs); tt[0]+=time.time()-t; t=time.time(); X=scan2(cn,jobs,leaf,T=T); tt[1]+=time.time()-t; t=time.time(); Y=scan2(cn,jobs,big); tt[2]+=time.time()-t; R.extend(zip(A,X,Y)); C[0]+=len(jobs); return A
mixed.scan_many=patched; near=mixed.solve_near; import json; from collections import deque
import pickle; KEEP=[]
F=open(sys.argv[3],'w'); w=lambda x,t:float((x@t).min()); Q=deque(); t0=time.time()
def scan(cn,jobs):
    if time.time()-t0>float(sys.argv[2]): pickle.dump(KEEP,open(sys.argv[3]+'.pkl','wb')); sys.exit()
    n=len(R); out=patched(cn,jobs); Q.clear(); Q.extend(R[n:]); return out
def solved(t,prior,**k):
    while Q:
        q=Q.popleft()
        if q[0].shape==t.shape and np.allclose(q[0],t):
            if not any(np.isnan(z).any() for z in q):
                pr=np.asarray(prior)/np.sum(prior); A,X,Y=q; F.write(json.dumps({'instinct':w(pr,Y),'1 turn':w(near(A,pr)[0],Y),'2 small':w(near(X,pr)[0],Y),'2 small+1':w(near((A+X)/2,pr)[0],Y),'2 big':w(near(Y,pr)[0],Y),'cA':float(np.corrcoef((A-A.mean()).ravel(),Y.ravel())[0,1]),'cX':float(np.corrcoef(X.ravel(),Y.ravel())[0,1]),'sec':(tt/C[0]).tolist(),'parts':(T/C[0]).tolist()})+'\n'); F.flush(); KEEP.append((A,X,Y,pr))
            break
    return near(t,prior,**k)
mixed.scan_many=scan; mixed.solve_near=solved
teams=sim.usable_teams(load_pool('/home/user/pokemon/data/teams_tournament.packed')); seed=int(sys.argv[1])
while True:
    seed+=1000; random.seed(seed);np.random.seed(seed);torch.manual_seed(seed); sim.play([sim.Game(a,o)]*3,teams,concurrency=3,seed=seed,hook=mixed.Mixed(a,near=True,play=False,options=6,replies=14,p=.3,seed=seed))

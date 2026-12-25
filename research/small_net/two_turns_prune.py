import pickle,sys,math,numpy as np; sys.path.insert(0,'/home/user/pokemon')
from vgcbot.mixed import solve_near
from vgcbot.counted import regret_matching
S='/tmp/claude-0/s/988754756702/scratchpad/'; D=[x for i in (1,2,3,4) for x in pickle.load(open(S+f'tt{i}.out.pkl','rb'))]; print(len(D),'turns, cells',np.mean([d[0].size for d in D]))
w=lambda x,t:float((x@t).min()); base=np.array([w(solve_near(A,p)[0],Y) for A,X,Y,p in D]); print('1 turn %.4f'%base.mean())
def sub(A,p,r,c):
    x,_=solve_near(A,p); _,y=regret_matching(A,300); rows=list(np.argsort(-(x+.05*p))[:r]); val=A[rows]; sc=np.asarray(y)+np.maximum(0,.1-(val-val.min(1,keepdims=True))).max(0)
    return rows,list(np.argsort(-sc)[:c])
for name,f in [('all small',lambda A,X,p:X),('half',lambda A,X,p:(A+X)/2)]:
    d=np.array([w(solve_near(f(A,X,p),p)[0],Y) for A,X,Y,p in D])-base; print('%-14s cells all  %+.4f +- %.4f'%(name,d.mean(),2*d.std()/len(d)**.5))
for r,c in ((2,3),(3,3),(3,4),(3,6),(4,4),(4,6)):
    for mixw in (1.,.6):
        d=[]
        for A,X,Y,p in D:
            rows,cols=sub(A,p,r,c); ix=np.ix_(rows,cols); T=A.copy(); new=mixw*X[ix]+(1-mixw)*A[ix]; T+=(new-A[ix]).mean(); T[ix]=new; d.append(w(solve_near(T,p)[0],Y))
        d=np.array(d)-base; print('%dx%d weight %.1f cells %2d %+.4f +- %.4f'%(r,c,mixw,r*c,d.mean(),2*d.std()/len(d)**.5))

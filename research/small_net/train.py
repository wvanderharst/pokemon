# python nntrain.py <kind> <w> <d> <layers> <seconds> <threads> <out>       trains on d1-d3, tests on games of d4
import sys,time,math; sys.path.insert(0,'/tmp/claude-0/s/988754756702/scratchpad'); from nnet import *
S='/tmp/claude-0/s/988754756702/scratchpad/nn/'; kind,w,d,L,secs,th,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]),sys.argv[7]; torch.set_num_threads(th); torch.manual_seed(0)
def load(k): return np.load(S+k+'.npy',mmap_mode='r')
K=['species','items','abilities','moves','mon_x','move_x','field_x','present','est_x','dmg_x']; X={k:load(k) for k in K}; y=load('y'); cut=int(load('cut')); n=cut; te=np.arange(cut,len(y))[::max(1,(len(y)-cut)//12000)]; Xt=to(X,te); yt=np.array(y[te])
m=Small(kind,w,d,L); print(sys.argv[1:5],'params %.2fM'%(sum(p.numel() for q,p in m.named_parameters() if not q.startswith(('sp.','it.','ab.','mo.')))/1e6),'train',n,'test',len(te),flush=True)
opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-4); t0=time.time(); rng=np.random.default_rng(0); step=0; last=t0
def test():
    m.eval()
    with torch.no_grad(): p=torch.cat([torch.sigmoid(m({k:v[i:i+1000] for k,v in Xt.items()})) for i in range(0,len(te),1000)]).numpy()
    m.train(); return 'mean miss %.3f corr %.3f'%(np.abs(p-yt).mean(),np.corrcoef(p,yt)[0,1])
while time.time()-t0<secs:
    f=(time.time()-t0)/secs; [g.__setitem__('lr',1.5e-3*min(1,step/200+.05)*(.5+.5*math.cos(math.pi*f))+1e-5) for g in opt.param_groups]
    i=np.sort(rng.integers(0,n,512)); l=F.binary_cross_entropy_with_logits(m(to(X,i)),torch.as_tensor(np.array(y[i]))); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1); opt.step(); step+=1
    if time.time()-last>secs/5: last=time.time(); print(sys.argv[1:5],'%.0fs step %d epochs %.1f'%(time.time()-t0,step,step*512/n),test(),flush=True)
print(sys.argv[1:5],'END',test()); torch.save(dict(a=(kind,w,d,L),s=m.state_dict()),S+out)

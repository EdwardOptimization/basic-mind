from final_run import *
import json,os
fields='healthy awake storm mid pure caps low delay torque silent checks used'.split()
def decode(j,z):
 a=np.load(anchor)['dna'].astype(float)
 scale=np.array([.14,.24,.35,.2,.10,.09,.25,.42,.65,.45,.5,.6,.55,.33,.33,.4,.4,.72,.7,.7,.45,.65,.7,.7]+[.4,.18,.35,.35]*4+[.55,.18,.38,.38]+[.55]*8)
 positive=[0,1,2,4,5,13,14,15,16,17,20,21,22,23]
 v=scale*np.clip(z,-2,2)
 d=a+v;d[...,positive]=a[positive]*np.exp(v[...,positive])
 d[...,:3]=a[:3];d[...,4:7]=a[4:7]
 return d.astype('f')
def propose(r,g,j):
 x=np.random.default_rng(950000+r*100+g).standard_normal((48,54))
 return np.concatenate([x,-x])[:,:34+j].copy()
def rank(x):
 low=x[:,:,6]
 loss=(x[:,:,1:3].sum(2)>0).sum(1)+((low>0)&(x[:,:,7]>200)).sum(1)
 fit=np.where(low>0,.35*x[:,:,3]+.65*(x[:,:,4]+2*x[:,:,5]),0.).mean(1)
 return np.lexsort((-fit,loss)),loss,fit
def advance(c,v,s,eps,order):
 w=np.log(12.5/np.arange(1,13));w/=w.sum()
 z=eps[order[:12]];u=w@z
 v=.8*v+.048*u/max(1e-8,np.linalg.norm(u))
 v*=.12/max(.12,np.linalg.norm(v))
 s=s*np.exp(.055*np.clip(w@(z*z-1),-1,1)-.004)
 return np.clip(c+v,-1.25,1.25),v,np.clip(s,.05,.4)
mix=[10,2,40,32,10,8,40,32]
def cfg(g):
 if g==101:return [(1501+i,i%4,[10,160,0,mix[i//4]][i%4]) for i in range(24)]
 return [(1001+(g-1)*4+i,i,m) for i,m in enumerate([10,160,0,mix[(g-1)%8]])]
def evaluate_train(j,dna,config):
 genes=dna.astype('d')
 out=np.empty((len(dna),len(config),12))
 for n in [8,6]:
  idx=[i for i,(_,k,m) in enumerate(config) if (k==3)==(n==6)]
  if not idx:continue
  masks=np.array([config[i][2] for i in idx],np.int32)
  data_list=[weather(config[i][0],1,n,16500) for i in idx]
  y=np.empty((len(dna),len(idx),12))
  args=(masks,genes,*(np.concatenate(t) for t in zip(*data_list)),y)
  f=lib(n,j).train
  f.argtypes=[ct.c_int]*2+[ct.c_void_p]*6
  assert f(len(dna),len(idx),*(a.ctypes.data for a in args))==28
  out[:,idx]=y
 assert np.isfinite(out).all()
 return out
def evolve(j,r):
 tag=f'S1_r{r}'
 c=np.zeros(34+j);v=c.copy();s=np.full_like(c,.19)
 pool=[];origins=[]
 with open(f'results/{tag}_training.csv','w') as fp:
  wr=csv.writer(fp).writerow
  wr(['gen','candidate','seed','scenario','mask',*fields,'loss','fitness','rank'])
  for g in range(1,102):
   config=cfg(g)
   if g==101:dna=np.stack(pool)
   else:
    eps=propose(r,g,j)
    dna=decode(j,c+s*eps)
   file=Path(f'raw/{tag}_{g:02}.npz')
   if file.exists():
    rec=np.load(file)
    assert np.array_equal(rec['dna'],dna)
    x=rec['metrics']
   else:
    x=evaluate_train(j,dna,config)
    np.savez_compressed('.step.npz',dna=dna,metrics=x)
    os.replace('.step.npz',file)
   order,loss,fit=rank(x)
   for i in order:
    for k,(seed,sc,mask) in enumerate(config):
     wr([g,i,seed,tests[1+sc],mask,*x[i,k],loss[i],fit[i],order.tolist().index(i)+1])
   fp.flush()
   i=order[0]
   if g==101:break
   c,v,s=advance(c,v,s,eps,order)
   if g%20 in (9,0):
    pool.extend([decode(j,c),dna[i]])
    origins.extend([f'center{g}',f'elite{g}'])
   print(time.ctime(),tag,g,int(loss[i]),round(fit[i],2),flush=True)
 assert len(pool)==20 and len(np.unique(pool,axis=0))==20
 dest=Path(f'raw/{tag}.npz')
 if dest.exists():assert np.array_equal(np.load(dest)['dna'],dna[i])
 else:
  np.savez(dest,dna=dna[i]);dest.chmod(0o444)
 return dict(arm=tag,choice=int(i),origin=origins[i],fitness=float(fit[i]),loss=int(loss[i]),bytes=dna[i].nbytes,sha256=sha(dest))
if __name__=='__main__':
 import shutil
 check();check('inputs')
 assert not Path('frozen.sha256').exists()
 winners=[evolve(18,r) for r in (1,2)]
 win=min(winners,key=lambda x:(x['loss'],-x['fitness']))
 check();check('inputs')
 shutil.copyfile('raw/'+win['arm']+'.npz','raw/EvoDNA-S1.npz')
 Path('raw/EvoDNA-S1.npz').chmod(0o444)
 Path('results/selection.json').write_text(json.dumps(dict(winners=winners,best=win['arm']),indent=2))
 with open('frozen.sha256','x') as f:
  for file in ['locked.sha256','results/selection.json','raw/EvoDNA-S1.npz','raw/S1_r1.npz','raw/S1_r2.npz','results/S1_r1_training.csv','results/S1_r2_training.csv']:print(sha(file),file,sep='  ',file=f)
 check('frozen')
 print('Frozen',winners,flush=True)

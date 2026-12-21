from run import *
import json
fields='healthy awake storm pre pure caps low delay torque silent checks pure_active'.split()
from params import center
scale=np.array([0.]*8+[.33,.33,.4,.4,.39,.44,.4,.65,.4,.55,.5,.55,.55,.55,.48,.10,.55,.3,.7,.035,.25,.6,.6,.65,.65,.32])
def decode(z):
 d=center*np.exp(scale*np.clip(z,-2,2))
 d[...,12]=d[...,12].clip(40,150)
 for k,b in [(23,.99),(27,.996),(28,1.),(33,1.)]:d[...,k]=np.minimum(d[...,k],b)
 return d.astype('f')
def propose(r,g,n):
 x=np.random.default_rng(940000+r*100+g).standard_normal((48,34))
 return np.concatenate([x,-x])[:,:n].copy()
def rank(x):
 low=x[:,:,6]
 loss=(x[:,:,1:3].sum(2)>0).sum(1)+((low>0)&(x[:,:,7]>200)).sum(1)
 fit=np.where(low>0,x[:,:,4]+2*x[:,:,5]+.25*x[:,:,3],0.).mean(1)
 return np.lexsort((np.arange(len(x)),-fit,loss)),loss,fit
def advance(c,v,s,eps,order):
 w=np.log(12.5/np.arange(1,13));w/=w.sum()
 z=eps[order[:12]];u=w@z
 v=.8*v+.048*u/max(1e-8,np.linalg.norm(u))
 v*=.12/max(.12,np.linalg.norm(v))
 s=s*np.exp(.055*np.clip(w@(z*z-1),-1,1)-.004)
 return np.clip(c+v,-1.25,1.25),v,np.clip(s,.05,.4)
def cfg(r,g):
 if g==41:return [(1501+i,i%4,[10,160,0,[10,2,40,32][i//4]][i%4]) for i in range(16)]
 return [(1001+(g-1)*4+i,i,m) for i,m in enumerate([10,160,0,[10,2,40,32,10,8,40,32][(g-1)%8]])]
def evaluate_train(mode,dna,config):
 genes=dna.astype('d')
 out=np.empty((len(dna),len(config),12))
 for n in [8,6]:
  idx=[i for i,(_,k,m) in enumerate(config) if (k==3)==(n==6)]
  masks=np.array([config[i][2] for i in idx],np.int32)
  y=np.empty((len(dna),len(idx),12))
  args=(masks,genes,*(np.concatenate(t) for t in zip(*(weather(config[i][0],1,n) for i in idx))),y)
  f=getattr(lib(n),'train'+str(n))
  f.argtypes=[ct.c_int]*3+[ct.c_void_p]*6
  assert f(mode,len(dna),len(idx),*ptr(*args))==28
  out[:,idx]=y
 assert np.isfinite(out).all()
 return out
def evolve(mode,r):
 tag=groups[mode-5]+f'_r{r}'
 c=np.zeros(34);v=c.copy();s=np.full_like(c,.19)
 pool=[];origins=[]
 with open(f'results/{tag}_training.csv','w') as fp:
  wr=csv.writer(fp).writerow
  wr(['gen','candidate','seed','scenario','mask',*fields,'loss','fitness','rank'])
  for g in range(1,42):
   config=cfg(r,g)
   if g==41:dna=np.stack(pool)
   else:
    eps=propose(r,g,len(c));dna=decode(c+s*eps)
   file=Path(f'raw/{tag}_{g:02}.npz')
   if file.exists():
    rec=np.load(file)
    assert np.array_equal(rec['dna'],dna)
    x=rec['metrics']
   else:
    x=evaluate_train(mode,dna,config)
    np.savez_compressed('tmp/step.npz',dna=dna,metrics=x)
    os.replace('tmp/step.npz',file)
   order,loss,fit=rank(x)
   for j,i in enumerate(order):
    for k,(seed,sc,mask) in enumerate(config):
     wr([g,i,seed,tests[sc],mask,*x[i,k],loss[i],fit[i],j+1])
   fp.flush()
   i=order[0]
   if g==41:break
   c,v,s=advance(c,v,s,eps,order)
   if g%5==3:
    pool.extend([decode(c),dna[i]])
    origins.extend([f'center{g}',f'elite{g}'])
   print(time.ctime(),tag,g,int(loss[i]),round(fit[i],2),flush=True)
 assert len(pool)==16
 dest=Path(f'raw/{tag}.npz')
 if dest.exists():assert np.array_equal(np.load(dest)['dna'],dna[i])
 else:
  np.savez(dest,dna=dna[i]);dest.chmod(0o444)
 return dict(arm=tag,choice=int(i),origin=origins[i],fitness=float(fit[i]),loss=int(loss[i]),bytes=dna[i].nbytes,sha256=sha(dest))
if __name__=='__main__':
 check();check('inputs')
 assert not Path('frozen.sha256').exists()
 winners=[evolve(i,r) for r in [1,2] for i in range(5,7)]
 best=min(winners,key=lambda x:(x['loss'],-x['fitness']))
 Path('raw/champion.npz').write_bytes(Path('raw/'+best['arm']+'.npz').read_bytes())
 Path('raw/champion.npz').chmod(0o444)
 Path('results/selection.json').write_text(json.dumps(dict(winners=winners,champion=best['arm'],by_arm={a:min((x for x in winners if x['arm'].startswith(a)),key=lambda x:(x['loss'],-x['fitness']))['arm'] for a in groups}),indent=2))
 with open('frozen.sha256','x') as f:
  for file in ['results/selection.json','raw/champion.npz']+[f"raw/{x['arm']}.npz" for x in winners]:print(sha(file),file,sep='  ',file=f)
 print('Frozen',winners,flush=True)

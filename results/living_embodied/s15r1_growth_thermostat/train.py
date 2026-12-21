import ctypes as ct, numpy as np, csv, os, time, json, hashlib, subprocess
from pathlib import Path
from datetime import datetime, timezone
def stamp():return datetime.now(timezone.utc).isoformat()
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(files):
 for p in files.split():subprocess.run(['sha256sum','--quiet','-c',p+'.sha256'],check=True)
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(p,rows):
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rng(s):return np.random.Generator(np.random.PCG64(s))
def streams(s,L):
 n=rng(20000+s).standard_normal((50*L,50))
 w=rng(40000+s).standard_normal((L,3))*[.2,.2,.05];w[20:40]*=10
 return np.concatenate([.005*n,n[:,38:]],axis=1),w
def ptr(*arrays):
 assert all(a.flags.c_contiguous for a in arrays)
 return [ct.c_void_p(a.ctypes.data) for a in arrays]
def batch(lib,arms,genes,s,L):
 n,w=streams(s,L);out=np.empty((len(arms),4,3))
 assert genes.dtype==np.float32 and genes.shape==(len(arms),61) and arms.dtype==np.int32
 lib.batch(len(arms),L,*ptr(arms,genes,n,w,out))
 assert np.isfinite(out).all() and (out[:,:,2]==0).all()
 return out[:,:,:2]
def star(a,g):return [1.,.841344746,.59+.39*np.tanh(2*np.tanh(.5*float(g[60]))),None][a]
def perturb(r):
 gen=rng(60000+r)
 return gen.normal(0,.35,61),gen.standard_normal((140,16,61))
def rank(x):
 return ((x[:,None]>x).sum(1)+.5*((x[:,None]==x).sum(1)-1))/31-.5
def train(lib):
 par=[perturb(r) for r in range(2)]
 mu=np.array([[p[0]]*4 for p in par]);m=np.zeros_like(mu);v=m.copy()
 arms=np.repeat(np.arange(4,dtype='i'),32)
 curves=np.zeros((140,2,4,32,4,2));pool=np.zeros((4,2,4,61),'f')
 best=np.full((2,4),-np.inf);bg=np.zeros((2,4),int);rows=[]
 L=90;start=time.monotonic()
 print(stamp(),'training start',flush=True)
 for t in range(1,141):
  sd=.30-.20*(t-1)/139
  for r in range(2):
   h=par[r][1][t-1];h=np.concatenate([h,-h])
   pop=(mu[r,:,None,:]+sd*h).astype('f')
   pop[[0,1,3],:,60]=0
   seed=1000+500*r+t
   curves[t-1,r]=batch(lib,arms,pop.reshape(-1,61),seed,L).reshape(4,32,4,2)
   for a in range(4):
    uk=curves[t-1,r,a].mean(1);fit=2*uk.sum(1);i=fit.argmax()
    if t>100 and fit[i]>best[r,a]:
     best[r,a]=fit[i];pool[a,r,3]=pop[a,i];bg[r,a]=t
    grad=rank(fit)@h/32
    m[r,a]=.9*m[r,a]+.1*grad;v[r,a]=.999*v[r,a]+.001*grad**2
    mu[r,a]+=.06*(m[r,a]/(1-.9**t))/(np.sqrt(v[r,a]/(1-.999**t))+1e-8)
    g=mu[r,a].astype('f')
    if a!=2:g[60]=0
    if t in (100,120,140):pool[a,r,(t-100)//20]=g
    rows.append(dict(gen=t,rep=r,arm='ABCD'[a],seed=seed,L=L,fitness=fit.mean(),best=fit[i],U=uk[:,0].mean(),K=uk[:,1].mean(),mean_star=star(a,g),best_star=star(a,pop[a,i])))
  elapsed=time.monotonic()-start
  if t==2:
   L=int(np.clip(round(90*(2250-elapsed)/(69*elapsed)),120,330))
   write('raw/calibration.json',dict(T=elapsed,L=L,utc=stamp()))
  print(stamp(),t,round(elapsed,2),'next L',L,flush=True)
  if t%5==0 or t<=2:
   table('results/evolution.csv',rows)
   np.savez('tmp/running.npz',curves=curves[:t],mu=mu,m=m,v=v,pool=pool,best=best,bg=bg)
   os.replace('tmp/running.npz','tmp/state.npz')
 os.replace('tmp/state.npz','raw/training.npz')
def selection(lib):
 raw=np.load('raw/training.npz');pool=raw['pool'].reshape(32,61);arms=np.repeat(np.arange(4,dtype='i'),8)
 res=np.stack([batch(lib,arms,pool,s,330) for s in range(8217,8225)])
 means=res.mean((0,2));scores=2*means.sum(1);wins=scores.reshape(4,8).argmax(1)+8*np.arange(4)
 rows=[]
 for i,(u,k) in enumerate(means):
  a=i//8;r=i%8//4
  rows.append(dict(arm='ABCD'[a],rep=r,kind=['mean100','mean120','mean140','draw'+str(raw['bg'][r,a])][i%4],U=u,K=k,score=scores[i],rho_star=star(a,pool[i]),winner=int(i in wins)))
 best=1 if scores[wins[1]]>=scores[wins[2]] else 2
 return res,rows,[pool[j,:(61 if a==2 else 60)].tobytes() for a,j in enumerate(wins)],best
def seal(lib):
 check('sources initial training')
 res,rows,genes,best=selection(lib)
 assert len(set(genes))==4
 np.save('raw/validation.npy',res);table('results/selection.csv',rows)
 for a,g in zip('ABCD',genes):Path('raw/'+a+'.f32').write_bytes(g)
 lock='# S1.5-R1 盲测前封存\n\n'+stamp()+'\n\n沿用初始登记。验证优胜及 E 来源为 '+'ABCD'[best]+'。\n\n'
 for row in rows:
  if row['winner']:lock+=str(row)+'\n\n'
 lock+='训练锁 '+digest('training.sha256')+'\n'
 Path('LOCK.md').write_text(lock)
 paths=['LOCK.md','training.sha256','results/evolution.csv','results/selection.csv']+sorted(map(str,Path('raw').glob('*')))
 Path('frozen.sha256').write_text(''.join(digest(p)+'  '+p+'\n' for p in paths))
 check('frozen');print(stamp(),'FROZEN',flush=True)
if __name__=='__main__':
 check('sources initial training')
 assert not Path('LOCK.md').exists()
 lib=ct.CDLL('./tmp/train.so');lib.batch.restype=None
 train(lib);seal(lib)

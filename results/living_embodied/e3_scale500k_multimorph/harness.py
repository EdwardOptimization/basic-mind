from pathlib import Path
import csv,sys,json,hashlib,os,subprocess,ctypes as ct,numpy as np
import sim8 as sim
from sim8 import lib,ptr,fields,decode
from policy import physical
from evolve import digest
arms=['EvoDNA-500k','Explore-Frozen','RandomDNA','Frozen-Base','L1e-HandRef']
seeds=tuple(range(101,109))
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
def trace_id(t):return sha(np.delete(t,8,axis=1))
def save(path,data):
 Path(path).write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda z:z.item())+'\n')
def replay(t,seeds,mask,N,shadow=False):
 gs=[];winds=[];noise=[]
 for s in seeds:
  a,r=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
  gs.append(np.column_stack([r*np.cos(a),r*np.sin(a)]))
  rng=np.random.default_rng(20000+s)
  rng.normal(size=(16500,3*N+14))
  w=rng.normal(size=(16500,3))*.2;w[1500:3000]*=10;winds.append(w)
  noise.append(np.random.default_rng(90000+s).uniform(-1,1,(16500,N)).astype('f'))
 e=np.zeros((len(seeds),5))
 a=[np.ascontiguousarray(t,'d'),np.stack(gs),np.stack(winds),np.stack(noise),e]
 rc=ct.CDLL('./independent.so').play(N,mask,len(seeds),int(shadow),*[ct.c_void_p(z.ctypes.data) for z in a])
 assert not rc and e[:,:4].max()<1e-8 and not e[:,3].any() and (e[:,4]==48000*mask.bit_count()).all(),(rc,e)
 return e
def ref(t):
    n=(t.shape[1]-16)//2
    v = t[:, 0] * 1000
    aw = t[:, 3] > 0
    b = t[:, 16:].astype(np.float32).view(np.uint32)
    diff = (b[:, :n] != b[:, n:]).any(1)
    ret = aw[15000:]
    idx = np.nonzero(ret)[0]
    lat = t[3000:13500, 8][aw[3000:13500]]
    return np.array(
        [
            v[:1500].mean(),
            aw[:1500].sum(),
            diff[:1500].sum(),
            aw[1500:3000].sum(),
            (idx[-1] + 1) * 20 if idx.size else 0,
            (diff[15000:] & ~ret).sum(),
            v[13500:15000].mean(),
            t[13500:15000, 1].sum(),
            v[12000:15000].mean(),
            v[4500:6000].mean(),
            t[:, 2].min() <= 0,
            0,
            t[:1500, 2].min(),
            t[3000:15000, 1].sum(),
            aw[3000:15000].sum(),
            np.sort(lat)[int(0.99 * len(lat))] if len(lat) else 0,
            aw[13500:15000].sum(),
            v[3000:15000].mean(),
            0,
            0,
            (diff & ~aw).sum(),
            (t[:3000,2]<=0).sum(),
        ]
    )


def symmetry(d):
    g = np.array(d, dtype="d")
    r = np.random.default_rng(391727)
    x = r.uniform(-3, 3, (100000, 5)).astype("f")
    x[:, 4] = abs(x[:, 4])

    def native(x):
        out = np.empty((len(x), 3), "f")
        lib.odd(
            len(x), ptr(g), ct.c_void_p(x.ctypes.data), ct.c_void_p(out.ctypes.data)
        )
        return out.astype(float)

    y = native(x)
    rev = x.copy()
    rev[:, :4] *= -1
    z = x.copy()
    z[:, :4] = 0
    dormant = x.copy()
    dormant[:, 4] = 0

    def soft(a):
        return a / np.sqrt(1 + a * a)

    h = soft(x[:, [3, 0, 1, 2]] @ g[24:40].reshape(4, 4).T)
    calc = soft(h @ g[40:].reshape(3, 4).T) * g[21:24] * x[:, 4, None]
    return dict(
        samples=len(x),
        odd=abs(y + native(rev)).max(),
        zero=abs(native(z)).max(),
        inactive=abs(native(dormant)).max(),
        double_check=abs(y - calc).max(),
    )


def scored(a):
    result=a.copy()
    result[np.ix_(a[:,10]>0,[6,7,8,9,13,17])]=0.
    return result

def get_trace(module,d,seeds,arm,mask,hand=None):
 if arm==arms[-1]:
  assert hand is not None
  return None,hand
 if arm==arms[2]:
  a=[module.run(decode(np.random.default_rng(80000+s).normal(0,.36,52)),[s],trace=True) for s in seeds]
  return tuple(np.vstack([z[k][0] for z in a]) for k in [0,1])
 a,t=module.run(d,seeds,mode={arms[0]:0,arms[1]:1,arms[3]:2}[arm],trace=True,cfg=[[mask,1,1]]*len(seeds))
 return a[0],t[0]
def evaluate(module,d,seeds,arm,mask,hand=None):
 a,t=get_trace(module,d,seeds,arm,mask,hand)
 n=module.N
 assert t.shape==(len(seeds),16500,16+2*n) and np.isfinite(t).all()
 stats=np.stack(list(map(ref,t)))
 if a is not None:
  np.testing.assert_allclose(stats,a,atol=1e-8,rtol=0)
  assert not a[:,11].any()
 assert not t[:,13500:15000,15].any() and not np.diff(t[:,13499:15000,12:15],axis=1).any()
 if arm in [arms[1],arms[3]]:assert not t[:,:,12:16].any()
 rec=replay(t,seeds,mask,n)
 shadow=replay(t,seeds,mask,n,True)
 detail=dict(metrics=stats,replay=rec,shadow=shadow,ids=np.array([trace_id(z) for z in t]),
             writes=t[:,:1500,15].sum(1),velocity=t[:,:,0],captures=t[:,:,1].astype('u1'),gate=(t[:,:,3]>0),upright=(t[:,:,2]>0))
 if arm==arms[0]:
  detail['timing']=t[:,:,8]
 return detail
def load_hand(seeds):
 return np.stack([np.load(f'tmp/hand_{s}.npy') for s in seeds])
def write_summary(path,data,seeds):
 with open(path,'w',newline='') as f:
  w=csv.writer(f)
  w.writerow(['arm','seed',*fields,'scored_pure','scored_pure_caps','scored_late','scored_early','scored_caps','scored_damage'])
  for name,rec in data.items():
   for s,row,z in zip(seeds,rec['metrics'],physical(rec['metrics'])):w.writerow([name,s,*row,*z])
def poison():
 import mujoco
 loader=str(Path('inject.so').resolve())+':'+str(Path(mujoco.__path__[0])/'libmujoco.so.4.2.0')
 subprocess.run([sys.executable,'-B','poison.py'],env={**os.environ,'LD_PRELOAD':loader},check=True)
def dev():
 from check import align
 assert not Path('raw/dev0.npz').exists()
 subprocess.run(['sha256sum','-c','raw/selection.sha256'],check=True)
 d=np.load('raw/evo_dna_500k.npz')['dna']
 save('results/alignment.json',[align(n,d,1) for n in (8,6)])
 subprocess.run([sys.executable,'-B','handref.py'],check=True)
 hand=load_hand(seeds)
 for s in seeds:Path(f'tmp/hand_{s}.npy').unlink()
 tables={}
 for i,name in enumerate(arms):
  print(name,flush=True)
  rec=evaluate(sim,d,seeds,name,10,hand)
  np.savez_compressed(f'raw/dev{i}.npz',**rec)
  tables[name]=rec
 write_summary('results/dev_summary.csv',tables,seeds)
 poison()
if __name__=='__main__':dev()

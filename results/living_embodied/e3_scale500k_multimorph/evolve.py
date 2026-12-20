from policy import *
import sim6 as c,sim8 as q
from pathlib import Path
import json,csv,time,hashlib,os
def digest(p):
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def genes(g,state):
 eps=propose(np.random.default_rng(438731+g))
 return eps,q.decode(state[0]+state[2]*eps)
def record(g):return Path(f'raw/g{g:03}.npz')
def getstate(r):return tuple(r[k] for k in ('center','velocity','sd'))
def birth():
 data=json.loads(Path('raw/birth.json').read_text())
 for k in data:
  a=np.array(data[k])
  assert a[:,0].mean()>=250 and a[:,12].min()>0 and a[:,17].mean()<a[:,0].mean()
 for a in json.loads(Path('raw/baseline.json').read_text()).values():assert not np.array(a)[:,21].any()
def main():
 import gpu8,gpu6
 from check import align
 assert not Path('raw/evo_dna_500k.npz').exists()
 birth()
 files=['evolve.py','policy.py','core.hpp','native.cpp','controller.cu','raw/quad.xml','raw/net.bin','raw/crawler.xml','raw/crawler.bin','raw/warm_crawler6.npz','check.py','select_cpu.py']+[f'{f}{n}.{ext}' for n in [6,8] for f,ext in [('native','so'),('kernels','so'),('sim','py'),('gpu','py')]]
 lock=Path('raw/training.sha256')
 hashes=''.join(f'{digest(f)}  {f}\n' for f in files)
 if lock.exists():assert hashes==lock.read_text()
 else:lock.write_text(hashes)
 a=[align(n,q.decode(np.zeros(52)),1) for n in (6,8)]
 assert all(m['max_error']<1e-5 and m['active'] for m in a)
 Path('results/initial_align.json').write_text(json.dumps(a))
 print('init warp',flush=True)
 quad=gpu8.Engine(POP*8,TRAIN);crawl=gpu6.Engine(POP*4,TRAIN)
 print('prefix',flush=True)
 qb,cb=q.prefixes(),c.prefixes()
 state=init()
 header='gen lives quad_lives crawler_lives feasible min_loss best_fit best_front best_mix best_crawler gpu_sec gpu_lives_s elapsed'.split()
 elapsed=0
 with open('results/evolution.csv','w',newline='') as f:
  write=csv.writer(f).writerow;write(header)
  for g in range(1,GEN+1):
   start=time.monotonic()
   path=record(g)
   if path.exists():
    with np.load(path) as rec:
     state=getstate(rec);row=rec['row'].tolist();elapsed=row[-1]
    write(row);continue
   eps,dna=genes(g,state)
   qs,qa,cs,ca=schedule(g)
   qm=q.margins(dna,qb);cm=c.margins(dna,cb)
   t=time.monotonic()
   x=quad.run(dna,qs,qa);y=crawl.run(dna,cs,ca)
   dur=time.monotonic()-t
   x,y,qm,cm=[z.astype("f").astype("d") for z in (x,y,qm,cm)]
   front,mix=x[:,:4],x[:,4:]
   order,loss,fit=rank(front,mix,y,qm,cm)
   state=advance(state,eps,order)
   j=order[0];elapsed+=time.monotonic()-start
   row=[g,g*LIVES,g*8*POP,g*4*POP,int((loss==0).sum()),loss.min(),fit[j],*[score(u)[j] for u in [front,mix,y]],dur,LIVES/dur,elapsed]
   np.savez_compressed('tmp/step.npz',qseed=qs,cseed=cs,qcfg=qa,ccfg=ca,quad=x.astype('f'),crawl=y.astype('f'),qm=qm.astype('f'),cm=cm.astype('f'),order=order,loss=loss,fit=fit,center=state[0],velocity=state[1],sd=state[2],best=dna[j],row=row)
   os.replace('tmp/step.npz',path)
   write(row);f.flush()
   print('gen',*row,flush=True)
if __name__=='__main__':main()

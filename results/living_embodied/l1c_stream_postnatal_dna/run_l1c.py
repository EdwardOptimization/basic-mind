from core import *
import json,hashlib,multiprocessing as mp,sys
from pathlib import Path
arms=['StreamDNA','StreamHand','MetaCritic','Online-Adam','Frozen-Base']
rates=[None,None,.00001,.00001,None]
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def probe(seed,d,arm):
 q=Quad(seed);o=q.reset()
 v=[];acts=[]
 for i in range(1500):
  if d is None or arm=='Frozen-Base' or (arm!='Online-Adam' and not d['final_gate']):
   z=net(actor,o)[0]
  elif arm in arms[:2]:
   if i:o[16:24]=copy
   z,h=net(actor,o);copy=np.tanh(z)
   z=z+d['W']@np.concatenate((z,.025*h,[.3]))
  else:
   o[16:24]*=d['gain']
   z=net([d[f'a{j}'] for j in range(6)],o)[0]*d['gain']
  u=np.tanh(z);acts.append(u)
  o,s,_=q.step(u);v.append(s)
 return np.array(v),np.array(acts)
def execute(job):
 seed,arm,formal=job
 p=np.fromfile('raw/stream_dna.pt','f') if arm==arms[0] else None
 counts=[0,0]
 def wrap(f,j):
  def hook(*a,**kw):
   counts[j]+=1
   if arm in arms[:2]:raise RuntimeError('gradient')
   return f(*a,**kw)
  return hook
 old=torch.autograd.backward,torch.autograd.grad
 torch.autograd.backward=wrap(old[0],0);torch.autograd.grad=wrap(old[1],1)
 try:
  d=life(seed,arm,p,lr=rates[arms.index(arm)])
 finally:torch.autograd.backward,torch.autograd.grad=old
 m=d['metrics']
 stats=dict(arm=arm,seed=seed,healthy=m[:1500,0].mean()*1000,early=m[3000:4000,0].mean()*1000,late=m[9000:12000,0].mean()*1000,injury=m[3000:12000,0].mean()*1000,caps=m[9000:12000,1].sum(),pen=m[:,5].max(),p99=np.percentile(m[:,6],99))
 print(stats,flush=True)
 if formal:
  cf=life(seed,arm,p,lr=rates[arms.index(arm)],inject=True)
  for k in d:
   a,b=d[k],cf[k]
   if k=='metrics':a,b=a[:,:6],b[:,:6]
   assert np.asarray(a).tobytes()==np.asarray(b).tobytes(),k
  d.update(cf_delta=np.max(np.abs(d['u']-cf['u'])),counts=counts)
  d.setdefault('replay',0)
  for name,state in [('pre',None),('post',d)]:
   d[name],d[name+'acts']=probe(seed,state,arm)
  np.savez(f'raw/{arm}_{seed}.npz',**d)
 return stats
if __name__=='__main__':
 formal='--formal' in sys.argv
 if formal:
  lock=json.load(open('frozen.json'))
  assert all(sha(k)==v for k,v in lock['hash'].items())
  assert not list(Path('raw').glob('*.npz'))
 with mp.Pool(8) as pool:rows=pool.map(execute,[(s,a,formal) for a in [arms[j] for j in [2,3,0,1,4]] for s in (range(101,111) if formal else [1,2])],chunksize=1)
 if not formal:json.dump(rows,open('results/injury_gate.json','w'),indent=2)

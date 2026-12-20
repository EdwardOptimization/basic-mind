"""Run only as a separate isolated interpreter for the L1e-HandRef arm."""
import sys,os
assert __name__=='__main__' and sys.flags.isolated
sys.path.insert(0,os.getcwd())
from shared import *
import types
assert sys.argv[1] in ('dev','formal')
formal=sys.argv[1]=='formal'
if formal: assert Path('raw/formal_release.sha256').exists()
class Tensor(np.ndarray):
 def numpy(self):return np.asarray(self)
def reader(*args,**kwargs):
 w=load()
 return {k:{i:v.view(Tensor) for i,v in w[k].items()} for k in ('actor','pred')}|{'scale':w['scale'].view(Tensor)}
# The reference uses torch only to deserialize the checkpoint.
sys.modules['torch']=types.SimpleNamespace(load=reader)
sys.modules['quad_env']=quad
ref=path.parent
sys.path.insert(0,str(ref))
import common as cm
from synergy_stream import Stream
B=dict(np.load(ref/'raw/healthy_basis.npz'))
def run(seed):
 q=quad.Quad(seed);x=q.reset()
 obs,force=cm.weather(seed,16500)
 st=Stream(8,128,B,seed)
 gate=cm.Gate(8)
 metrics=np.zeros(18);trace=np.zeros((16500,5))
 clock=time.perf_counter_ns
 times=np.zeros((16500,2))
 mask=[1,3];dead=[7,9]
 def hook(d,i):
  if d.qfrc_actuator[7]!=0 or d.qfrc_actuator[9]!=0:raise AssertionError()
 for t in range(16500):
  if t==3000:q.hook=hook
  if t==15000:del q.hook
  begin=clock()
  x=x+obs[t]
  active=gate.check(x)
  h,y=cm.net(x)
  pure=13500<=t<15000
  if active:
   if pure:st.xi=np.zeros_like(st.w)
   else:st.tick()
   u=st.act(h,y)
   if t<1500:metrics[6]+=1
   elif t<3000:metrics[7]+=1
   elif t<15000:metrics[9]+=1
   else:metrics[8]=(t-14999)*20
  else:u=np.tanh(y)
  gate.predict(x,u)
  mid=clock()
  x,v,cap=q.step(u,mask if 3000<=t<15000 else (),force[t],audit=3000<=t<15000)
  post=clock()
  if active and not pure:
   st.update(v);metrics[13]+=1
   if t<1500:metrics[14]+=1
  finish=clock()
  times[t]=[(mid-begin+finish-post)*1e-6,(finish-begin)*1e-6]
  if t<1500:metrics[0]+=v
  elif t<3000:metrics[1]+=v
  elif t<15000:
   if 4500<=t<6000:metrics[2]+=v
   if t>=12000:metrics[3]+=v
   if pure:metrics[4]+=v
   metrics[5]+=v
   if 1-2*(q.d.qpos[4]**2+q.d.qpos[5]**2)<=0:metrics[10]=1
   metrics[11]+=1-metrics[10]
  else:metrics[12]+=v
  metrics[15]+=cap
  trace[t,:4]=v,active,metrics[13],metrics[10]
 metrics[15]+=1;metrics[16]=16500
 assert not np.any(q.d.warning.number) and abs(q.d.time-330)<1e-6
 np.savez_compressed("raw/front_%d_L1e-HandRef.npz"%seed,trace=trace,times=times)
 return dict(seed=seed,**dict(zip(names,decode(metrics,16500)[0])),p99_ms=np.percentile(times[:,0],99),total_p99_ms=np.percentile(times[:,1],99))
for s in (range(601,617) if formal else range(101,109)):
 f=Path('raw/hand%d.csv'%s)
 if not f.exists():
  row=run(s);write(f,[row]);print(row)

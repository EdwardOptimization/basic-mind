"""Independent Python Quad replay, isolated from the controller."""
from evaluate import *
def replay(i):
 a=np.load('raw/dev.npy',mmap_mode='r')[i]
 s=101+i//4
 q=env.Quad(s);x=q.reset()
 noise,force=weather(s,16500)
 ctrl=np.zeros(8)
 delta=np.zeros(5)
 dead=(1,3)
 def hook(d,sub):
  if hit:delta[4]=max(delta[4],abs(d.qfrc_actuator[7]),abs(d.qfrc_actuator[9]))
 q.hook=hook
 for t,r in enumerate(a):
  hit=3000<=t<15000
  obs=x+noise[t]
  delta[0]=max(delta[0],np.max(abs(obs-r[11:49])))
  _,y=net(r[11:49].astype('f'))
  delta[1]+=np.tanh(y).tobytes()!=r[57:].astype('f').tobytes()
  if hit:
   q.prev[[1,3]]=np.array([np.sin(t*.91),np.cos(t*.37)])*8.
  x,v,cap=q.step(r[49:57].copy(),dead=dead if hit else (),force=force[t],audit=hit)
  if hit:assert q.m.actuator_gear[1,0]==q.m.actuator_gear[3,0]==0
  delta[2]=max(delta[2],abs(v-r[0]))
  delta[3]=max(delta[3],np.max(abs(q.d.qpos[:2]-r[9:11])))
  assert cap==r[2]
 return delta.tolist()
if __name__=='__main__':
 import multiprocessing as mp
 with mp.get_context('fork').Pool(12) as pool:
  errors=pool.map(replay,range(16))
 P('results/replay.json').write_text(json.dumps(errors,indent=2))
 print(np.max(errors,axis=0))

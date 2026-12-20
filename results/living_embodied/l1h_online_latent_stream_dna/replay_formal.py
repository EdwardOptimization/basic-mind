from evaluate import *
from seal import require_lock
def life(i):
 hand=i>=112
 rear=64<=i<112
 seed=301+((i-112) if hand else ((i-64)//3 if rear else i//4))
 dead=(5,7) if rear else (1,3)
 a=np.load('raw/hand.npy' if hand else 'raw/formal.npy',mmap_mode='r')[i-112 if hand else i]
 q=env.Quad(seed);x=q.reset()
 noise,force=weather(seed,16500)
 err=np.zeros(9)
 def audit(d,sub):
  err[0]+=1
  for k in dead:
   err[1]=max(err[1],abs(d.qfrc_actuator[6+k]))
   err[2]+=q.m.actuator_gear[k,0]!=0
 q.hook=audit
 for t,r in enumerate(a):
  injury=3000<=t<15000
  obs=x+noise[t]
  err[3]=max(err[3],np.max(abs(obs-r[11:49])))
  _,y=net(r[11:49].astype('f'))
  err[4]+=np.tanh(y).tobytes()!=r[57:].astype('f').tobytes()
  # Corrupt the torque readout, never the physical inputs.
  q.d.qfrc_actuator[:]=1.e6 if t%2 else -1.e6
  err[5]+=q.obs().tobytes()!=x.tobytes()
  if injury:q.prev[list(dead)]=np.array([np.sin(t*.91),np.cos(t*.37)])*8.
  x,v,cap=q.step(r[49:57].copy(),dead=dead if injury else (),force=force[t],audit=injury)
  err[6]=max(err[6],abs(v-r[0]))
  err[7]=max(err[7],np.max(abs(q.d.qpos[:2]-r[9:11])))
  err[8]+=cap!=r[2] or q.d.xmat[1,8]!=r[1]
 return [i,seed,*err]
if __name__=='__main__':
 require_lock()
 import multiprocessing as mp
 with mp.get_context('fork').Pool(14) as pool:
  result=pool.map(life,range(128),chunksize=1)
 np.save('raw/shadow.npy',np.array(result))
 print(np.max(result,axis=0))

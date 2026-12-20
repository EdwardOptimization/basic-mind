from engine import *
import runpy
Quad=runpy.run_path(str(EXT/'quad_env.py'))['Quad']
def replay(s,tr,mask=10,shadow=False):
 q=Quad(int(s));q.reset()
 extra=np.random.default_rng(93000+s).normal(size=(T,len([i for i in range(8) if mask>>i&1])))*13 if shadow else None
 wind=np.frombuffer(stream(s)[0],dtype='d',count=T*3,offset=16*T).reshape(T,3)
 bad=tuple(i for i in range(8) if (mask>>i)&1)
 error=0.;tau=0.;n=0
 def check(d,i):
  nonlocal tau,n
  tau=max(tau,max(abs(d.qfrc_actuator[6+j]) for j in bad));n+=len(bad)
 for t in range(T):
  injury=3000<=t<15000
  q.hook=check
  if shadow and injury:q.prev[list(bad)]=extra[t]
  x,v,c=q.step(tr[t,8:16].astype('f'),bad if injury else (),wind[t],audit=injury)
  e=max(abs(q.d.qpos[0]-tr[t,6]),abs(q.d.qpos[1]-tr[t,7]),abs(v*1000-tr[t,0]),abs(c-tr[t,2]))
  if e>1e-6:raise ValueError((s,t,e,v,tr[t,:8],q.d.qpos[:2],q.goal))
  error=max(e,error)
 return dict(max_error=error,tau=tau,n=n)
if __name__=='__main__':
 rows,trace=batch([(1,10,0,True,np.zeros(D))],True)
 print(rows,replay(1,trace[0]))

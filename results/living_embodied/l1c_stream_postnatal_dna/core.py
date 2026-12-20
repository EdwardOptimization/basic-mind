import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np,torch,time
from quad_env import Quad
from postnatal_dna import Stream,Detector
warm='../l1b_living_quadruped/raw/warm.pt'
g2='../../self_practicing_mind/g2_meta_local_dna/raw/evolved_dna.pt'
w=torch.load(warm,map_location='cpu',weights_only=False)
P=torch.load(g2,map_location='cpu',weights_only=False)
scale=w['scale'].numpy()
def params(k):
 return [v.numpy() for v in w[k].values()]
actor=params('actor')
pred=params('pred')
def net(a,o):
 A,b,C,d,E,f=a
 h=np.tanh(C@np.tanh(A@o+b)+d)
 return E@h+f,h
def injury(q,mask,gear=-1,damping=.36):
 q.m.actuator_gear[mask,0]=gear
 q.m.dof_damping[np.array(mask)+6]=damping
mask=[1,3,5,7]
def life(seed,arm,p=None,breed=False,lr=None,inject=False):
 perturb=np.random.default_rng(seed+4000)
 cf=np.random.default_rng(seed+5000)
 q=Quad(seed);o=q.reset();rng=np.random.default_rng(seed+2000);r=np.random.default_rng(seed+3000)
 stream=arm in ('StreamDNA','StreamHand')
 s=Stream(38,128,8,p) if stream else Detector(8)
 if arm in ('MetaCritic','Online-Adam'):
  from critic import Critic
  agent=Critic(arm,lr)
 else:agent=None
 T=900 if breed else 13500
 a,b,c=(50,150,T) if breed else (1500,3000,12000)
 if breed:
  rr=np.random.default_rng(seed);idx=rr.choice(8,rr.integers(1,4),replace=False)
  gear=rr.choice([-1.,-.8,.25],len(idx),p=[.6,.25,.15]);bias=rr.uniform(-.1,.1,len(idx))
  damp=rr.choice([.36,5.4],len(idx),p=[.9,.1])
 data={k:np.empty((T,n)) for k,n in dict(u=8,force=3,pos=3,goal=2,metrics=7,obs=38).items()}
 def noise(t):
  return rng.normal(size=38)*(.01 if a<=t<b else .001)
 o+=noise(0)
 for t in range(T):
  if t==b:
   if breed:injury(q,idx,gear,damp)
   else:injury(q,mask)
  if t==c:injury(q,mask,1)
  force=rng.normal(size=3)*(2 if a<=t<b else .2)
  data['pos'][t]=q.d.qpos[:3];data['goal'][t]=q.goal
  data['obs'][t]=o
  start=time.perf_counter_ns()
  if stream and s.active and t: o_tr=o.copy();o_tr[16:24]=copy
  else:o_tr=o
  z,h=net(actor,o_tr);copy=np.tanh(z)
  active=s.active and arm!='Frozen-Base'
  if stream and active:
   x=s.features(z,h)
   z=z+s.W@x
  elif agent and (active or arm=='Online-Adam'):
   inp=o.copy();inp[16:24]*=agent.gain
   z=net(agent.par,inp)[0]*agent.gain
  u=np.tanh(z)
  us=(time.perf_counter_ns()-start)/1000
  if active:
   xi=perturb.normal(size=8)*(.025 if stream else .04)
   u=np.clip(u+xi,-1,1)
  if breed and t>=b:q.prev[idx]+=bias
  data["u"][t]=u;data["force"][t]=force
  if inject:setattr(q.d,"qfrc_actuator",cf.normal(0,1e6,q.m.nv))
  n,v,cap=q.step(u,force=force,audit=not breed)
  if inject:
   setattr(q.d,"qfrc_actuator",cf.normal(0,1e6,q.m.nv))
   n=q.obs()
  n+=noise(t+1)
  err=(n-o-net(pred,np.concatenate((o,u)).astype('f'))[0]*scale)[8:16]
  command=o[16:24]
  td=0;updated=0
  if active and stream:
   ntr=n.copy();ntr[16:24]=copy
   td=s.update(x,xi,err,command,v+cap,h,net(actor,ntr)[1]);updated=1
  if active and agent:updated=agent.learn(o,u,n,v+cap,s.score)
  s.detect(err,command)
  data['metrics'][t]=v,cap,q.d.xmat[1,8]>.7,active,updated,q.pen,us
  o=n
 data['final_gate']=s.active
 if stream:data.update(W=s.W,H=s.H,steps=s.steps)
 if agent:data.update(agent.export())
 return data

from morph_gen import *
def depth(d):return max(0.,-d.contact.dist.min(initial=0.))
class Env:
 def __init__(self,seed,n,fault=True,train=False):
  self.m=m=model(seed,n)
  self.d=d=mj.MjData(m)
  mj.mj_forward(m,d)
  low=min(d.geom_xpos[i,2]-abs(d.geom_xmat[i,8])*m.geom_size[i,1]-m.geom_size[i,0] for i in range(2,m.ngeom))
  d.qpos[2]+= .002-low
  mj.mj_forward(m,d)
  assert depth(d)==0
  r=np.random.default_rng(seed+1234567)
  self.enc,self.port=r.permutation(n),r.permutation(n)
  self.sign=r.choice([-1.,1.],n)
  self.bad=int(r.integers(n)) if fault else -1
  self.onset,self.gain=(int(r.integers(350,651)), -r.uniform(.75,1.)) if train else (500,-.5)
  self.prev=np.zeros(n)
  self.t=0
  # gravity x,y, COM height, heading unit vector, COM horizontal velocity
  heading=r.uniform(-.7,.7,10)
  self.goals=np.c_[r.uniform(-.24,.24,(10,2)),r.uniform(.18,.31,10),np.cos(heading),np.sin(heading),r.uniform(-.25,.25,(10,2))]
 def obs(self):
  d=self.d
  R=d.xmat[1].reshape(3,3)
  mj.mj_subtreeVel(self.m,d)
  v=d.subtree_linvel[1]
  z=d.subtree_com[1,2]
  self.actual=np.r_[-R[2,:2],z,R[:2,0]/max(1e-8,np.linalg.norm(R[:2,0])),v[:2]]
  self.goal=self.goals[min(9,self.t//100)]
  return np.c_[d.qpos[7:][self.enc],d.qvel[6:][self.enc],self.prev].astype('f'),np.r_[R[2,2],-R[2],d.qvel[3:6],z,v,self.goal].astype('f')
 def step(self,u,record=False):
  d=self.d
  cmd=self.prev*self.sign
  if self.t>=self.onset and self.bad>=0:cmd[self.bad]*=self.gain
  d.ctrl[self.port]=cmd
  self.prev=u.copy()
  self.t+=1
  if record:
   self.log=[]
   for i in range(4):
    mj.mj_step(self.m,d)
    self.log.append(np.r_[d.qpos,d.qvel,depth(d)])
  else:mj.mj_step(self.m,d,nstep=4)
  mj.mj_forward(self.m,d)
  x,g=self.obs()
  err=(self.actual-self.goal)/[.3,.3,.09,.55,.55,.45,.45]
  score=float(g[0]>.5)*np.exp(-np.mean(err**2))
  return x,g,score

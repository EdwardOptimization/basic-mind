import hands,numpy as np,mujoco as mj
def probe(n,bend,T=0):
 m=mj.MjModel.from_xml_string(hands.xml(n,bend));d=mj.MjData(m)
 mj.mj_forward(m,d)
 def gap():
  return np.array([min(mj.mj_geomDistance(m,d,i,j,.1,None) for i in np.flatnonzero(m.geom_contype==1) for j in ix) for ix in np.flatnonzero(m.geom_contype==4).reshape(-1,4)])
 g=gap()
 if T:
  mj.mj_step(m,d,nstep=T)
  print(n,'gap mm',g*1e3, gap()*1e3,d.qpos[:3],d.qfrc_constraint[6:].reshape(-1,4)[:,1])
 return g
if __name__=='__main__':
 for n in [16,20]:
  l=np.full(n//4,-.2);h=l+.6
  for _ in range(26):
   mid=(l+h)/2
   ok=probe(n,mid)>1.e-6
   l,h=np.where(ok,l,mid),np.where(ok,mid,h)
  print(n,h.tolist());probe(n,h,2000);probe(n,h,36000)

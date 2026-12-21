import time,sys,json,csv,hashlib,os
from setup_data import *
import mujoco_warp as mw,warp as wp
assert len(os.sched_getaffinity(0))<=2
def reset_segment(e,k):
 # State tail defined by controller.cu: gx, gy, dist, out[22], t, spawn.
 raw=e.bufs[0].numpy().copy()
 f=raw.view('f');i=raw.view('i')
 assert (i[:,-2]==k).all()
 old=i[:,-1].copy()
 assert old.max()<2048
 goals=e.bufs[4].numpy()[e.bufs[1].numpy()[:,0],old]
 t=e.d.time.numpy().copy()
 mw.reset_data(e.m,e.d)
 e.d.time.assign(t)
 q=e.d.xquat.numpy().copy();q.fill(0);q[:,:,0]=1;e.d.xquat.assign(q)
 assert np.array_equal(e.d.qpos.numpy(),np.broadcast_to(e.base.qpos0.astype('f'),e.d.qpos.shape))
 assert not e.d.qvel.numpy().any() and not e.d.qacc_warmstart.numpy().any()
 digest=lambda r:hashlib.sha256(r.view('f')[:,:-27].tobytes()+r.view('f')[:,-25:-1].tobytes()).hexdigest()
 h=digest(raw)
 f[:,-27:-25]=goals
 i[:,-1]+=1
 e.bufs[0].assign(raw)
 chk=e.bufs[0].numpy()
 assert digest(chk)==h and np.array_equal(chk,raw)
 return [k,h,int(old.min()),int(old.max())]
def check(e,n,k):
 s=e.bufs[0].numpy().view('i')
 assert (s[:,-2]==k).all()
 mask=e.bufs[1].numpy()[:,1] if k>3000 and (k<=15000 or n==6) else np.zeros(e.B,'i')
 dead=(mask[:,None]>>np.arange(n))&1
 gear=e.m.actuator_gear.numpy()
 damp=e.m.dof_damping.numpy()
 assert np.array_equal(gear[:,:,0],1-dead) and not gear[:,:,1:].any()
 assert np.array_equal(damp[:,6:],np.where(dead,10,.36).astype('f'))
 assert np.array_equal(e.d.xfrc_applied.numpy()[:,1,:3],e.bufs[3].numpy()[e.bufs[1].numpy()[:,0],k-1,3*n+14:3*n+17])
 assert not (dead*e.d.qfrc_actuator.numpy()[:,6:]).any()
 return dict(tick=k,dead=int(dead.sum()),worlds=e.B,force_gear_damping_tau=True)
for n in [6,8]:
 g=engine(n)
 for S in [8,32]:
  seeds=list(range(1,S+1))
  print('init',n,S,flush=True)
  e=g.Engine(32*S,seeds,16500)
  assert e.bufs[3].shape[0]==S
  assert len(set(hashlib.sha256(x).digest() for x in e.bufs[3].numpy()))==S
  for name in (['Baseline','Fixed','Shoot'] if S==8 else ['Multi','Combo']):
   print('begin',name,n,time.time(),flush=True)
   shoot=name in ('Shoot','Combo')
   if name!='Baseline':e.m.opt.tolerance.fill_(e.base.opt.tolerance)
   wp.synchronize()
   t0=time.perf_counter()
   e.reset(dna,seeds,cfg(n,S))
   assert np.array_equal(e.d.qpos.numpy(),np.broadcast_to(e.base.qpos0.astype('f'),e.d.qpos.shape)) and not e.d.qvel.numpy().any()
   t1=time.perf_counter()
   checks=[];resets=[];audit=0
   start=0
   for k in [1,3000,3001,4500,6000,7500,9000,10500,12000,13500,15000,15001,16500]:
    if shoot and start in range(3000,13500,1500):resets.append(reset_segment(e,start))
    e.replay(k-start)
    start=k
    if k in [1,3000,3001,13500,15000,15001,16500]:
     ta=time.perf_counter();checks.append(check(e,n,k));audit+=time.perf_counter()-ta
   t2=time.perf_counter()
   r=e.collect().reshape(32,S,22)
   t3=time.perf_counter()
   status=dict(name=name,n=n,S=S,B=e.B,T=e.T,tol=float(e.m.opt.tolerance.numpy()[0]),seconds=t2-t1-audit,throughput=e.B/(t2-t1-audit),inclusive=e.B/(t3-t0),audit_s=audit,resets=resets,checks=checks)
   print('done',name,n,status['throughput'],r[:,:,10].sum(),flush=True)
   np.savez_compressed(f'results/{name}{n}',r=r,cfg=cfg(n,S),fields=g.sim.fields)
   json.dump(status,open(f'results/{name}{n}.json','w'),indent=2)
  del e

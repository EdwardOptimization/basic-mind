import warp as wp, mujoco as mj, mujoco_warp as mw, numpy as np,time,json,sys
from setup_data import engine,dna
wp.config.use_precompiled_headers=False
wp.config.quiet=True
wp.init()
wp.set_device('cuda:0')
@wp.kernel
def loadstep(t:wp.array(dtype=int),src:wp.array3d(dtype=float),u:wp.array2d(dtype=float),f:wp.array2d(dtype=wp.spatial_vector),q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),w:wp.array2d(dtype=float),n:int):
 i=wp.tid()
 a=i%2
 k=t[0]
 for j in range(n):
  u[i,j]=src[a,k,j]
 f[i,1]=wp.spatial_vector(src[a,k,n],src[a,k,n+1],src[a,k,n+2],0.,0.,0.)
 if i>=4:
  for j in range(n+7):
   q[i,j]=src[a,k,n+3+j]
  for j in range(n+6):
   v[i,j]=src[a,k,2*n+10+j]
   w[i,j]=src[a,k,3*n+16+j]
@wp.kernel
def storestep(t:wp.array(dtype=int),dst:wp.array3d(dtype=float),q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),tau:wp.array2d(dtype=float),com:wp.array2d(dtype=wp.vec3),nac:wp.array(dtype=int),wid:wp.array(dtype=int),ne:wp.array(dtype=int),it:wp.array(dtype=int),n:int):
 i=wp.tid()
 k=t[0]
 for j in range(n+7):
  dst[i,k,j]=q[i,j]
 for j in range(n+6):
  dst[i,k,n+7+j]=v[i,j]
 for j in range(n):
  dst[i,k,2*n+13+j]=tau[i,6+j]
 count=int(0)
 for j in range(wp.min(nac[0],wid.shape[0])):
  if wid[j]==i:
   count+=1
 dst[i,k,3*n+13]=com[i,1][2]
 dst[i,k,3*n+14]=float(count)
 dst[i,k,3*n+15]=float(ne[i])
 dst[i,k,3*n+16]=float(it[i])
 dst[i,k,3*n+17]=float(nac[0])
@wp.kernel
def advance(t:wp.array(dtype=int)):
 t[0]+=1
def opt(x):
 if hasattr(x,'numpy'):return x.numpy().flatten().tolist()
 return float(x) if x is not None else None
def experiment(n):
 g=engine(n)
 ref=np.load(f'tmp/cpp{n}.npy')
 src=wp.array(ref.astype('f'))
 runs={}
 cfg=np.array([[0,1,1],[10,1,1]])
 for variant,cc,jj in [('orig',12,48),('tol',12,48),('contact',24,48),('jac',12,96)]:
  print(n,variant,flush=True)
  B=6
  base=mj.MjModel.from_xml_path('raw/quad.xml' if n==8 else 'raw/crawler.xml')
  d=mj.MjData(base);mj.mj_resetData(base,d);mj.mj_forward(base,d)
  a=mw.put_model(base);b=mw.put_data(base,d,nworld=B,nconmax=cc,njmax=jj)
  if variant=='tol':a.opt.tolerance.fill_(base.opt.tolerance)
  for name in ('body_mass','body_inertia','body_invweight0','dof_invweight0','body_subtreemass','actuator_acc0','geom_friction','actuator_gear','dof_damping'):
   v=getattr(a,name);arr=np.repeat(getattr(base,name)[None],B,axis=0).astype('f')
   if name=='actuator_gear':arr[1::2,1:4:2,0]=0
   if name=='dof_damping':arr[1::2,7:10:2]=10
   setattr(a,name,wp.array(arr,dtype=v.dtype))
  keys='solver cone iterations ls_iterations impratio ccd_iterations tolerance ls_tolerance ccd_tolerance integrator timestep disableflags enableflags'.split()
  details=dict(CPU={k:opt(getattr(base.opt,k)) for k in keys},GPU={k:opt(getattr(a.opt,k if k!='impratio' else 'impratio_invsqrt')) for k in keys},pool=b.naconmax,njmax=b.njmax,CPU_capacity=[base.nconmax,base.njmax])
  out=wp.zeros((B,6000,3*n+18))
  t=wp.zeros(1,dtype=wp.int32)
  def step():
   wp.launch(loadstep,B,[t,src,b.ctrl,b.xfrc_applied,b.qpos,b.qvel,b.qacc_warmstart,n])
   mw.step(a,b)
   wp.launch(storestep,B,[t,out,b.qpos,b.qvel,b.qfrc_actuator,b.subtree_com,b.nacon,b.contact.worldid,b.nefc,b.solver_niter,n])
   wp.launch(advance,1,[t])
  mw.reset_data(a,b);step();wp.synchronize()
  with wp.ScopedCapture(force_module_load=False) as cap:step()
  mw.reset_data(a,b);t.zero_()
  q=b.qpos.numpy().copy()
  assert np.array_equal(q[:2],ref[:,0,n+3:2*n+10].astype('f'))
  assert not b.qvel.numpy().any()
  q[2:4,2]=np.nextafter(q[2:4,2],np.float32(1))
  b.qpos.assign(q)
  details.update(z_ulp=float(q[2,2]-q[0,2]),gear=a.actuator_gear.numpy()[:2,:,0].tolist(),damp=a.dof_damping.numpy()[:2,6:].tolist(),warm_diff=float(abs(ref[:,0,3*n+16:4*n+22]-b.qacc_warmstart.numpy()[:2]).max()))
  wp.synchronize();start=time.perf_counter()
  for _ in range(6000):wp.capture_launch(cap.graph)
  wp.synchronize();details['seconds']=time.perf_counter()-start
  assert t.numpy()[0]==6000
  x=out.numpy().copy()
  assert np.isfinite(x).all() and not x[1,:,2*n+14:2*n+17:2].any()
  assert np.array_equal(b.xfrc_applied.numpy()[:2,1,:3],ref[:,-1,n:n+3])
  assert np.array_equal(b.ctrl.numpy()[:2],ref[:,-1,:n])
  details.update(max_contacts=float(x[:,:,-1].max()),max_constraints=float(x[:,:,-3].max()),max_iters=float(x[:,:,-2].max()))
  np.save(f'tmp/{variant}{n}',x)
  runs[variant]=details
  print(details,flush=True)
  print('errors',np.max(abs(x[:2,:,:n+7]-ref[:,:,4*n+24:5*n+31]),axis=2)[:,[0,3,199,999,1999,5999]],flush=True)
  del cap
 json.dump(runs,open(f'results/config{n}.json','w'),indent=2)
for n in [6,8]:experiment(n)

import numpy as np,warp as wp,time,csv,json
from setup_data import *
import mujoco_warp as mw
wp.config.use_precompiled_headers=False
wp.config.quiet=True
wp.init();wp.set_device('cuda:0')
@wp.kernel
def inputs(t:wp.array(dtype=int),src:wp.array3d(dtype=float),u:wp.array2d(dtype=float),f:wp.array2d(dtype=wp.spatial_vector),n:int):
 i=wp.tid()
 a=i%2
 k=t[0]//4
 for j in range(n):
  u[i,j]=src[a,k,j]
 f[i,1]=wp.spatial_vector(src[a,k,n],src[a,k,n+1],src[a,k,n+2],0.,0.,0.)
@wp.kernel
def inc(t:wp.array(dtype=int)):
 t[0]+=1
f=open('results/duplicates.csv','w')
o=csv.writer(f);o.writerow('n flag mask step unique spread_q spread_v err_q err_v seconds'.split())
for n in [6,8]:
 g=engine(n)
 src=wp.array(np.load(f'results/inputs{n}.npz')['ctrl_force'])
 ref=np.load(f'tmp/cpp{n}.npy')
 for flag in [0,1,2,4,7]:
  print('probe',n,flag,flush=True)
  code=Path(g.__file__).read_text().replace('self.m=a=mw.put_model(m)',f'self.m=a=mw.put_model(m);a.opt.deterministic={flag}')
  exec(code,g.__dict__)
  seeds=list(range(1,9))
  e=g.Engine(256,seeds,16500)
  a,b=e.m,e.d
  t=wp.zeros(1,dtype=int)
  def step():
   wp.launch(inputs,256,[t,src,b.ctrl,b.xfrc_applied,n])
   mw.step(a,b)
   wp.launch(inc,1,[t])
  step();wp.synchronize()
  with wp.ScopedCapture(force_module_load=False) as cap:step()
  e.reset(dna,seeds,cfg(n,8))
  gear=a.actuator_gear.numpy().copy();gear[1::2,1:4:2,0]=0;a.actuator_gear.assign(gear)
  damp=a.dof_damping.numpy().copy();damp[1::2,7:10:2]=10;a.dof_damping.assign(damp)
  t.zero_();wp.synchronize()
  elapsed=0;start=0
  for k in [1,4,200,1000,2000,6000]:
   t0=time.perf_counter()
   for _ in range(k-start):wp.capture_launch(cap.graph)
   wp.synchronize();elapsed+=time.perf_counter()-t0;start=k
   for j in [0,1]:
    q=b.qpos.numpy()[j::2];v=b.qvel.numpy()[j::2]
    r=ref[j,k-1,4*n+24:]
    o.writerow([n,flag,j*10,k,len(np.unique(np.c_[q,v],axis=0)),abs(q-q[:1]).max(),abs(v-v[:1]).max(),abs(q[0]-r[:n+7]).max(),abs(v[0]-r[n+7:2*n+13]).max(),elapsed])
   f.flush()
  if flag==7:
   # Call the same instrumented runner with the deterministic model captured at construction.
   text=Path('closed.py').read_text()
   block=text[text.index("   print('begin'"):text.index('  del e')]
   block=block.replace("if name!='Baseline':","if False:")
   exec(text[text.index('def reset_segment'):text.index('for n in [6,8]:')])
   name='Det';S=8
   exec('if True:\n'+block)
  del e,cap
f.close()

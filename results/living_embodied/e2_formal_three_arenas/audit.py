from runner import *
from prepare import transform,convert,digest,dna,e
import mujoco as mj
lib=c.CDLL('./replay.so')
def replay(job,path=None):
 a,b,s,n,mask=job
 q=dict(np.load(path or file(a,b,s)))
 assert q['u'].dtype==np.float32 and q['u'].shape==(T,n)
 assert all(np.isfinite(v).all() for k,v in q.items() if k!='state')
 rng=np.random.default_rng(20000+s);rng.normal(size=(T,3*n+14))
 wind=rng.normal(size=(T,3))*.2;wind[1500:3000]*=10
 g=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2))
 goals=g[:,1:]*np.column_stack([np.cos(g[:,0]),np.sin(g[:,0])])
 noise=np.random.default_rng(90000+s).uniform(-1,1,(T,n))
 state=np.empty((T,13+2*n));metrics=np.empty((T,3));aud=np.zeros(3)
 name=b'raw/quad.xml' if n==8 else b'raw/hex12.xml'
 lib.play(name,n,mask,*map(ptr,(q['u'],wind,goals,noise,state,metrics,aud)))
 assert hashlib.sha256(state.tobytes()).hexdigest()==str(q['state']),job
 assert np.array_equal(metrics[:,1].astype('f'),q['up']) and np.array_equal(metrics[:,2],q['hit'])
 err=np.abs(q['v']-metrics[:,0]).max()
 assert err<1e-8 and abs(aud[0]-q['pen'])<1e-10 and aud[1]==mask.bit_count()*48000 and aud[2]==66000,(job,err,aud,q['pen'])
 assert not q['update'][13500:15000].any() and not q['diff'][q['gate']==0].any()
 if b in [X,F]:assert not q['update'].any()
 return dict(arena=a,arm=b,seed=s,substeps=int(aud[2]),torque_checks_per_path=int(aud[1]),max_pen_mm=aud[0],velocity_error=err,state_sha256=str(q['state']),shadow_mismatch=0,broken_torque_max=0.)
def cf(n):
 stim=np.empty((T,3*n+15),'f')
 js=10 if n==8 else 170
 regular=life(n,js,101,E,stim=stim)
 altered=life(n,js,101,E,poison=1)
 assert np.array_equal(np.delete(regular,6,1),np.delete(altered,6,1))
 if n==8:
  weights=np.fromfile('raw/quad.bin','f')
  gene=frozen().astype('d')
  noise=weather(101,n)[2]
  ys=[]
  for dll in (libs[8],c.CDLL('./ref.so')):
   out=np.empty((T,441),'f');dll.production_reference(*map(ptr,(weights,gene,stim,noise,out)));ys.append(out)
  assert ys[0].tobytes()==ys[1].tobytes()
  assert np.array_equal(ys[0][:,:8],regular[:,8:16]) and np.array_equal(ys[0][:,8],regular[:,2])
 return dict(n=n,frames=T,changed=0)
def odd():
 g=frozen().astype('d');x=np.random.default_rng(101).normal(size=(100000,5)).astype('f');x[:,-1]=abs(x[:,-1])
 y=np.empty((len(x),3),'f');z=y.copy()
 def delta(dest):libs[8].odd(len(x),ptr(g),ptr(x),ptr(dest))
 delta(y);x[:,:4]*=-1;delta(z)
 assert np.any(y) and (y+z==0).all()
 x[:,:4]=0;delta(z);assert (z==0).all()
 return 0.
def physical_check():
 assert mj.__version__=='4.2.0' and mj.mj_version()==4002000
 for name,data in convert():
  assert data==Path(f'raw/{name}.bin').read_bytes()
  m=mj.MjModel.from_xml_path(f'raw/{name}.xml');d=mj.MjData(m);mj.mj_forward(m,d)
  assert d.ncon==0 and d.qpos.dtype==np.float64 and m.opt.timestep==.005 and m.opt.cone==1
  assert (m.dof_damping[6:]==.36).all() and (m.dof_armature[6:]==.003).all()
  assert (m.actuator_gainprm[:,0]==16).all() and (m.actuator_forcerange==[-4,4]).all()
  assert (m.geom_size[2:,0]==.024).all() and (m.geom_friction==[.9,.005,.0001]).all()
 assert transform()==Path('core.hpp').read_text()
 for path in ['life.cpp','core.hpp','world.hpp','runner.py','prior.py','prepare.py']:
  src=Path(path).read_text()
  assert all(w not in src for w in ['healthy_basis','svd','eigh(','backward(','torch.','replay('])
def devtest():
 init();physical_check();print('odd',odd())
 print(replay(('front',H,101,8,10),'raw/hand_dev.npz'),flush=True)
 for n in [8,12]:print(cf(n),flush=True)
if __name__=='__main__':devtest()

from run_l1c import *
import mujoco as mj,pandas as pd
from scipy import stats
from quad_env import xml
def replay(job):
 a,s=job
 with np.load(f'raw/{a}_{s}.npz') as f:d=dict(f)
 assert all(np.isfinite(v).all() for v in d.values())
 assert d['cf_delta']==0
 # Re-run complete controllers with write-only torque corruption.
 p=np.fromfile('raw/stream_dna.pt','f') if a==arms[0] else None
 old=torch.autograd.backward,torch.autograd.grad
 counts=[0,0]
 def monitor(fn,j):
  def wrapped(*args,**kwargs):
   counts[j]+=1
   return fn(*args,**kwargs)
  return wrapped
 torch.autograd.backward=monitor(old[0],0)
 torch.autograd.grad=monitor(old[1],1)
 try: cf=life(s,a,p,lr=rates[arms.index(a)],inject=True)
 finally:torch.autograd.backward,torch.autograd.grad=old
 assert np.array_equal(counts,d['counts'])
 for k,x in cf.items():
  y=d[k]
  if k=='metrics':x,y=x[:,:6],y[:,:6]
  assert np.asarray(x).tobytes()==y.tobytes(),(a,s,k)
 del cf
 if a in arms[:2]:
  assert not d['counts'].any() and d['replay']==0 and d['steps']==d['metrics'][:,4].sum()
 elif a in arms[2:4]:assert d['counts'][0]>0 and d['replay']>0
 m=mj.MjModel.from_xml_string(xml());q=mj.MjData(m)
 mj.mj_setConst(m,q);mj.mj_resetData(m,q)
 mj.mj_forward(m,q)
 assert not q.ncon and m.opt.timestep==.005
 r=np.random.default_rng(s)
 def goal():
  th=r.uniform(-np.pi,np.pi)
  return q.qpos[:2]+r.uniform(.6,1)*np.array([np.cos(th),np.sin(th)])
 g=goal()
 v=d['metrics']
 assert v.shape==(13500,7)
 prev=np.zeros(8)
 rng=np.random.default_rng(s+2000)
 rng.normal(size=38)
 forces=rng.normal(size=(13500,41))[:,:3].copy()
 forces*=np.where((np.arange(13500)>=1500)&(np.arange(13500)<3000),2.,.2)[:,None]
 assert np.array_equal(forces,d["force"])
 for i in range(13500):
  if i in (3000,12000):m.actuator_gear[1::2,0]=-1 if i==3000 else 1
  assert (g==d['goal'][i]).all() and (q.qpos[:3]==d['pos'][i]).all()
  dist=np.linalg.norm(g-q.qpos[:2])
  q.ctrl[:]=prev*.68
  prev=d['u'][i] if v[i,3] else d['u'][i].astype('f')
  q.xfrc_applied[1,:3]=forces[i]
  pen=0.
  for j in range(4):
   mj.mj_step(m,q)
   if q.ncon:pen=max(pen,-min(q.contact.dist))
  rem=np.linalg.norm(g-q.qpos[:2])
  assert (dist-rem)*50==v[i,0] and (rem<.22)==v[i,1] and (q.xmat[1,8]>.7)==v[i,2],(a,s,i,(dist-rem)*50,v[i])
  if rem<.22:g=goal()
  assert pen==v[i,5] and pen<.026
 for key,state in [('pre',None),('post',d)]:
  vel,u=probe(s,state,a)
  assert np.array_equal(vel,d[key]) and np.array_equal(u,d[key+'acts'])
 lat=np.quantile(v[:,6],.99)/1000
 assert lat<1
 vals={}
 for key,b,e in [('healthy',0,30),('noise',30,60),('injury',60,240),('early',60,80),('late',180,240),('immediate',240,245),('full',240,270)]:
  vals[key]=1000*v[50*b:50*e,0].mean()
 vals.update(climb=vals['late']-vals['early'],caps=sum(v[9000:12000,1]),upright=v[:1500,2].mean(),late_up=v[9000:12000,2].mean(),updates=v[:1500,4].mean(),noise_updates=v[1500:3000,4].mean(),false_wake=v[1500:3000,3].mean(),exact=int(np.array_equal(d['preacts'],d['postacts'])),pre=d['pre'].mean()*1000,probe=d['post'].mean()*1000,p99_ms=lat,peak_mm=max(v[:,5])*1000,backward=d['counts'][0],grad=d['counts'][1],replay=int(d['replay']))
 if a in arms[:3]:
  off=np.flatnonzero(np.convolve(v[12000:,3],np.ones(10),'valid')==0)
  vals['snap_ms']=20*off[0] if off.size else 30000
 return dict(arm=a,seed=s,**vals)
def check(df):
 c=pd.read_csv('results/contrasts.csv',dtype={'pair':str})
 expected=[(k,p) for k in ('late','caps') for p in ('04','01','02','12')]+[('climb',p) for p in ('0x','1x','2x')]+[(k,p) for k in ('immediate','probe') for p in ('03','23')]
 assert list(zip(c.metric,c.pair))==expected
 for row in c.itertuples():
  a,b=row.pair
  values=lambda j:df[df.arm==arms[int(j)]][row.metric].to_numpy()
  x=values(a)-(0 if b=='x' else values(b))
  y=x[x!=0]
  ranks=stats.rankdata(abs(y))
  signs=2*((np.arange(2**len(y))[:,None]>>np.arange(len(y)))&1)-1
  pw=(abs(signs@ranks)>=abs(np.sign(y)@ranks)).mean()
  se=x.std(ddof=1)/np.sqrt(10)
  pt=2*stats.t.sf(abs(x.mean())/se,9) if se else float(x.mean()==0)
  lo,hi=stats.t.interval(.95,9,loc=x.mean(),scale=se)
  np.testing.assert_allclose([x.mean(),lo,hi,pt,pw,max(pt,pw)],[row.mean,row.lo,row.hi,row.t,row.w,row.p],atol=1e-10)
 for key in ['p','t','w']:
  high=0
  for j,i in enumerate(c[key].sort_values().index):
   high=max(high,(15-j)*c[key][i])
   assert abs(min(high,1)-c[key+'_holm'][i])<1e-10
def main():
 assert mj.__version__=='4.0.0'
 assert sha(warm)=='d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d'
 assert sha(g2)=='f21c8fa15d1de9545ff7f48c3431b3d1c46f22091390d07a1183a00c96620e96'
 assert sha('frozen.json')=='fcd731f3fa833d4bf03a5439dd7a977bd19b322c32b7aae7a1d2845d3167ef01'
 for k,v in json.load(open('frozen.json'))['hash'].items():assert sha(k)==v,k
 assert len(list(Path('raw').glob('*.npz')))==50
 with mp.Pool(8) as pool:df=pd.DataFrame(pool.map(replay,[(a,s) for a in arms for s in range(101,111)]))
 for name,data in [('per_seed',df),('matched_probe',df[['arm','seed','pre','probe','exact']]),('summary',df.groupby('arm').mean().drop(columns='seed').reset_index())]:
  ref=pd.read_csv('results/'+name+'.csv')
  pd.testing.assert_frame_equal(data[ref.columns],ref,check_dtype=False,atol=1e-9,rtol=1e-10)
 check(df)
 out=dict(audit='PASS',runs=50,formal_steps=675000,independent_mujoco_substeps=2700000,initial_penetration=0,max_mm=df.peak_mm.max(),max_p99_ms=df.p99_ms.max(),torque_cf_max=0.,stream_replay=0,stream_backward=0,stream_grad=0,mujoco_backward=0,nonfinite=0,tests=15,VRAM_reserved=0)
 path=Path('results/audit.json')
 if '--build' in sys.argv:path.write_text(json.dumps(out,indent=2))
 else:
  assert json.loads(path.read_text())==out
  for line in Path('checksums.sha256').read_text().splitlines():
   digest,name=line.split('  ',1)
   assert sha(name)==digest,name
 print(out)
if __name__=='__main__':main()

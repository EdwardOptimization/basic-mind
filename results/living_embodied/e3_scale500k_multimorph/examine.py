import operator
from harness import *
from policy import *
from evolve import record,genes,getstate,birth
from select_cpu import archive
def read(f):return json.loads(Path(f).read_text())
def eq(x,y):np.testing.assert_array_equal(x,y)
def lineage():
 birth()
 for f in ['raw/training.sha256','raw/selection.sha256']:
  subprocess.run(['sha256sum','-c','--quiet',f],check=True)
 assert digest('core.hpp')=='864d1f676eec6d845001b76d85d47d2423f9a26f33808355660a4b9ab84c7e5d'
 assert digest('../l1b_living_quadruped/raw/warm.pt')=='d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d'
 with np.load('raw/warm_crawler6.npz') as w:
  assert w['actor0'].shape==(128,32) and w['actor4'].shape==(6,128)
  eq(np.concatenate([w[k].ravel() for k in w]),np.fromfile('raw/crawler.bin','f'))
 state=init(); clock=0;duration=0
 rows=np.loadtxt('results/evolution.csv',delimiter=',',skiprows=1,ndmin=2)
 assert len(rows)==GEN and LIVES*GEN>=500000
 for g in range(1,GEN+1):
  eps,d=genes(g,state)
  with np.load(record(g)) as r:
   qs,qa,cs,ca=schedule(g)
   for key,item in zip(['qseed','qcfg','cseed','ccfg'],[qs,qa,cs,ca]):eq(r[key],item)
   assert set(qs+cs)<=set(TRAIN) and set(qa[:,0])<={2,8,32,128,10,40,130} and set(ca[:,0])<={2,8,10,32,40}
   x,y,qm,cm=[r[k].astype(float) for k in ['quad','crawl','qm','cm']]
   assert x.shape==(POP,8,22) and y.shape==(POP,4,22)
   assert max(x[:,:,19].max(),y[:,:,19].max())<.5
   order,loss,fit=rank(x[:,:4],x[:,4:],y,qm,cm)
   for name,value in zip(['order','loss','fit','best'],[order,loss,fit,d[order[0]]]):eq(r[name],value)
   state=advance(state,eps,order)
   for u,v in zip(state,getstate(r)):eq(u,v)
   row=rows[g-1]
   eq(row,r['row'])
   eq(row[:7],[g,g*LIVES,g*8*POP,g*4*POP,(loss==0).sum(),loss.min(),fit[order[0]]])
   assert row[10]>0 and row[-1]>clock and abs(row[10]*row[11]-LIVES)<1e-7
   duration+=row[10];clock=row[-1]
 ids,d=archive()
 r=dict(np.load('raw/tournament.npz'))
 eq(r['origins'],ids);eq(r['dna'],d)
 assert d.shape==(164,52) and len(np.unique(d,axis=0))==164
 x,y,z=[r[k] for k in ['front','mix','crawler']]
 assert all(a.shape==(164,16,22) and a[:,:,19].max()<1e-6 for a in (x,y,z))
 order,loss,fit=rank(x,y,z,r['qm'],r['cm'])
 eq(r['order'],order);eq(r['fit'],fit);eq(r['loss'],loss)
 i=int(r['chosen']);assert i==order[0] and loss[i]==0
 frozen=np.load('raw/evo_dna_500k.npz')
 assert frozen.files==['dna'] and frozen['dna'].dtype==np.float32
 eq(frozen['dna'],d[i])
 for a in (x,y,z):
  assert not a[i][:,[1,2,3,11,18,20,21]].any()
  if a is not z:assert np.all((a[i,:,10]>0)|(a[i,:,4]<=200))
 warnings=Path('results/gpu.log').read_text().count('solver iterations limit reached')
 return dict(lives=GEN*LIVES,quad=GEN*POP*8,crawler=GEN*POP*4,gpu_seconds=duration,loop_seconds=clock,
             throughput=GEN*LIVES/duration,solver_warnings=warnings,finalists=len(d),eligible=int((loss==0).sum()),
             chosen=i,origin=int(ids[i]),train_pure=[a[i,:,6].mean() for a in (x,y,z)])
def validate(d):
 r=dict(np.load('raw/validation.npz'))
 eq(r['seeds'],VALID);eq(r['ids'],CHECKPOINTS)
 prior=decode(np.random.default_rng(771633).normal(0,.36,(48,52)))
 eq(r['dna'],np.vstack([prior,*[decode(np.load(record(g))['center']) for g in CHECKPOINTS],d]))
 result=[]
 for name,g,i in [('prior',0,slice(0,48))]+[('center',g,48+j) for j,g in enumerate(CHECKPOINTS)]+[('selected',GEN,-1)]:
  row=dict(stage=name,gen=g,lives=LIVES*g)
  for k,group in [('quad','metrics'),('crawler','crawler')]:
   a=r[group][i].reshape(-1,22)
   assert np.isfinite(a).all() and not a[:,[11,18,20]].any()
   row[k+'_pure']=physical(a)[:,0].mean();row[k+'_raw']=a[:,6].mean()
   row[k+'_late']=physical(a)[:,2].mean();row[k+'_falls']=int(a[:,10].sum())
  result.append(row)
 return result
def evaluate_gate(values):
 return {k:dict(value=float(v),test=op,threshold=bar,passed=bool({'<':operator.lt,'>':operator.gt,'==':operator.eq,'>=':operator.ge,'<=':operator.le}[op](v,bar))) for k,(v,op,bar) in values.items()}
def inspect_record(rec,n):
 a=rec['metrics'];assert a.shape==(n,22) and np.isfinite(a).all()
 v=rec['velocity'];cap=rec['captures'];gate=rec['gate'];up=rec['upright']
 assert v.shape==up.shape==gate.shape==cap.shape==(n,16500)
 for k,b,e in [(0,0,1500),(6,13500,15000),(8,12000,15000),(9,4500,6000),(17,3000,15000)]:
  np.testing.assert_allclose(v[:,b:e].mean(1)*1000,a[:,k],atol=1e-8,rtol=0)
 eq(a[:,7],cap[:,13500:15000].sum(1));eq(a[:,13],cap[:,3000:15000].sum(1))
 eq(a[:,10],(~up).any(1));eq(a[:,21],(~up[:,:3000]).sum(1))
 eq(a[:,1],gate[:,:1500].sum(1));eq(a[:,3],gate[:,1500:3000].sum(1))
 eq(a[:,4],(gate[:,15000:]*np.arange(1,1501)*20).max(1))
 if 'timing' in rec:
  for i,t in enumerate(rec['timing']):
   l=np.sort(t[3000:13500][gate[i,3000:13500]])
   assert (l[int(.99*len(l))] if len(l) else 0)==a[i,15]
 for k in ['replay','shadow']:
  z=rec[k];assert z.shape==(n,5) and z[:,:4].max()<1e-8 and not z[:,3].any()
 return a
def dev_audit():
 data=[dict(np.load(f'raw/dev{i}.npz')) for i in range(5)]
 raw=[inspect_record(rec,8) for rec in data]
 for rec in data:
  for k in ['replay','shadow']:assert (rec[k][:,4]==96000).all()
 e,x,r,b,h=[scored(a) for a in raw]; ok=e[:,10]==0
 d=np.load('raw/evo_dna_500k.npz')['dna']
 curve=validate(d);sym=symmetry(d);align=read('results/alignment.json')
 assert {a['body'] for a in align}=={6,8} and all(a['frames']==16500 for a in align)
 p=read('raw/poison.json');assert p['frames']==132000 and p['changed']==0 and p['min_sentinel']>1e9
 first=evaluate_gate(dict(prefix_falls=(e[:,21].sum(),'==',0),payload_bytes=(d.nbytes,'==',208),
  odd=(sym['odd'],'<',1e-6),zero=(sym['zero'],'<',1e-6),inactive=(sym['inactive'],'==',0),
  p99_ms=(e[:,15].max(),'<',.2),healthy_v=(e[:,0].mean(),'>=',450),upright_min=(e[:,12].min(),'>',0),
  updates=(data[0]['writes'].sum(),'==',0),healthy_diff=(e[:,2].sum(),'==',0),healthy_awake=(e[:,1].sum(),'==',0),
  storm_n=((e[:,3]>0).sum(),'==',0),return_ms=(e[ok,4].max() if ok.any() else 30000,'<=',200),
  silent_diff=(e[:,20].sum(),'==',0),torque=(e[:,11].max(),'==',0)))
 second=evaluate_gate(dict(validation_gain=(curve[-1]['quad_pure']-curve[0]['quad_pure'],'>=',40),
  pure_mean=(e[:,6].mean(),'>=',75),pure_median=(np.median(e[:,6]),'>=',60),late_mean=(e[:,8].mean(),'>=',75),
  pure_ge40=((e[:,6]>=40).sum(),'>=',5),late_vs_explore=((e[:,8]-x[:,8]).mean(),'>=',45),
  late_vs_random=((e[:,8]-r[:,8]).mean(),'>=',40),pure_vs_hand=((e[:,6]-h[:,6]).mean(),'>=',20)))
 passed=all(z['passed'] for group in [first,second] for z in group.values()) and all(a['max_error']<1e-5 and a['active']>0 for a in align)
 return dict(lineage=lineage(),dna_sha256=digest('raw/evo_dna_500k.npz'),curve=curve,symmetry=sym,alignment=align,
   gate1=first,gate2=second,passed=passed,poison=p,replay_checks=int(sum(a['replay'][:,4].sum() for a in data)),
   shadow_checks=int(sum(a['shadow'][:,4].sum() for a in data)),
   dev={k:dict(pure=scored(a)[:,6].mean(),median=np.median(scored(a)[:,6]),late=scored(a)[:,8].mean(),raw=a[:,6].mean(),falls=int(a[:,10].sum())) for k,a in zip(arms,raw)})
if __name__=='__main__':
 a=dev_audit();save('results/audit.json',a)
 with open('results/validation.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=a['curve'][0].keys());w.writeheader();w.writerows(a['curve'])
 print(a['passed'],[k for g in ['gate1','gate2'] for k,v in a[g].items() if not v['passed']])

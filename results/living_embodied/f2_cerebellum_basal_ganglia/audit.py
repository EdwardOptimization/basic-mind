"""Independent calculation. No calls to analyze.py, only raw file readers."""
from pathlib import Path
import csv, json, gzip, math, statistics as st
import numpy as np
R=Path('results')
def rows(name):
 with (R/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def eq(x,y):
 assert math.isclose(float(x),float(y),rel_tol=2e-9,abs_tol=2e-10),(x,y)
def seq(r,key,n):return np.array([float(r[key+str(i)]) for i in range(n)])
def pval(x):
 assert len(x)==8
 # A flip meets or exceeds the observed sum iff the flipped subset sums to <=0.
 return sum(math.fsum(x[j] for j in range(8) if mask>>j&1)<=5e-13 for mask in range(256))/256.
def pear(x,y):
 if max(x)==min(x) or max(y)==min(y):return 0.
 u=x-x.mean();v=y-y.mean()
 return float((u@v)/math.sqrt((u@u)*(v@v)))
def similarity(x,y):
 return st.mean(float(a@b/math.sqrt((a@a)*(b@b))) if a.any() and b.any() else 0. for a,b in zip(x,y))
def holm(p):
 order=sorted(range(len(p)),key=p.__getitem__)
 out=[0.]*len(p);last=0
 for i,j in enumerate(order):
  last=out[j]=max(last,min(1.,(len(p)-i)*p[j]))
 return out
def mcnemar(a,b):
 n=a+b
 return min(1.,2*sum(math.comb(n,k) for k in range(min(a,b)+1))/(2**n))
def safety(tag,field,profiles):
 blocks=rows(tag+'_blocks');timing=rows(tag+'_timing')
 cal=tag.startswith('cal')
 assert len(timing)==len(profiles)*8 and len(blocks)==len(timing)*(5 if cal else 11)
 risk={'always_up':[],'end_up':[],'all':[]}
 for k in profiles:
  for seed in range(3001,3009):
   def match(r):return int(r['seed'])==seed and int(r['profile'])==k
   life=list(filter(match,blocks))
   tm,=filter(match,timing)
   assert [int(r['start']) for r in life]==list(range(0,150 if cal else 330,30))
   assert sum(int(r['active']) for r in life)==int(tm['n_active'])
   for b in life:
    mask=(160 if field=='rear' else 40) if 60<=int(b['start'])<300 else 0
    assert int(b['mask'])==mask and int(b['checks'])==6000*mask.bit_count()
    assert int(b['candidates'])==750 and int(b['shortest'])>=2 and float(b['normerr'])<1e-6
    assert int(b['arm'])==2 and b['test']==field and b['branch']=='live'
    assert float(b['silent_max'])==float(b['torque'])==0
    if int(b['start'])<60:
     assert all(int(b[t])==0 for t in ['opened','writes','active','changes','pulses','diff','fits'])
   if not cal:
    last=life[-1]
    ms=max(int(last[t]) for t in ['last_open','last_ms'])
    if min(float(b['sublow']) for b in life)>0:risk['always_up'].append(ms)
    if float(last['end_up'])>0:risk['end_up'].append(ms)
    risk['all'].append(ms)
 p99=max(float(r['p99_ms']) for r in timing)
 assert p99<.2
 result=dict(lives=len(timing),timed=sum(int(b['n_active'])>0 for b in timing),p99_max_ms=p99,
             torque_checks=sum(int(b['checks']) for b in blocks),torque_max=0.,silent_max=0.,false_open=0,false_write=0,
             fits=sum(int(b['fits']) for b in blocks),pulses=sum(int(b['pulses']) for b in blocks))
 if not cal:
  result['repair']={k:dict(n=len(v),max_ms=max(v),timeout=sum(t>200 for t in v)) for k,v in risk.items()}
  result['reopen']=sum(int(b['reopen']) for b in blocks if int(b['start'])==300)
  result['restart']=sum(int(b['restart']) for b in blocks if int(b['start'])==300)
 return result
def independent():
 summary=json.loads((R/'summary.json').read_text())
 grid=rows('calibration')
 assert len(grid)==8
 configs=[(.64,.95,.75,.002,0,.00012),(.88,.95,.75,.008,.25,.00012),
 (.64,.98,.75,.008,0,.00048),(.88,.98,.75,.002,.25,.00048),
 (.64,.95,.95,.002,.25,.00048),(.88,.95,.95,.008,0,.00048),
 (.64,.98,.95,.008,.25,.00012),(.88,.98,.95,.002,0,.00012)]
 for k,r in enumerate(grid):
  assert int(r['profile'])==k and tuple(map(float,list(r.values())[1:7]))==configs[k]
 selected=json.loads((R/'selected.json').read_text())
 assert selected==summary['selection']
 mid=selected['profile']
 for key,val in selected.items():eq(grid[mid][key],val)
 audit={'safety':{},'recomputed':{},'blind_opened':False,'max_abs_grad_error':0.}
 checkpoints=iter(rows('checkpoint'));direction=iter(rows('direction'))
 passed=True
 for cal in [True,False]:
  profiles=range(8) if cal else [mid]
  L=2 if cal else 25; C=16 if cal else 32;T=4500 if cal else 12000
  clocks=[45,75] if cal else [30,90,150]
  seedfile=iter(rows('cal_seed' if cal else 'seed'))
  for field,n in [('rear',8),('crawler',6)]:
   tag=('cal_' if cal else 'gate_')+field;S=4+2*n;I=S+2
   sa=audit['safety'][tag]=safety(tag,field,profiles)
   branches=rows(tag+'_branches')
   assert len(branches)==len(profiles)*8*len(clocks)*C*2
   assert all(float(b['torque'])==0 and int(b['checks'])==8*L for b in branches)
   sa['branch_checks']=len(branches)*8*L
   pairs=iter(branches);snap=iter(rows(tag+'_state'))
   steps=np.loadtxt(R/(tag+'_steps.csv'+('.gz' if cal else '')),delimiter=',',usecols=(1,2,3,4,5,6,7,8,9),skiprows=1).reshape(len(profiles),8,T,9)
   for idx,k in enumerate(profiles):
    amp,gamma,lam,lr,wr,eta=configs[k]
    byseed=[]
    for i in range(8):
     seed=3001+i
     data=steps[idx,i]
     assert (data[:,:4]==[seed,2,k,1]).all() and (data[:,4]==np.arange(T)).all()
     assert np.isfinite(data).all() and (data[:,-1]<=data[:,-2]).all()
     pred=data[:,5]
     future=np.zeros(T-49)
     for j in reversed(range(50)):future=future*gamma+data[j:j+T-49,6]
     points=[]
     for t in clocks:
      def keycheck(b):
       assert b['test']==field and (int(b['seed']),int(b.get('profile',mid)),int(b['time']))==(seed,k,t)
      r=next(snap);keycheck(r)
      perm=seq(r,'perm',n).astype(int)
      assert sorted(perm)==list(range(n)) and (perm!=np.arange(n)).all()
      x=seq(r,'x',I);grad=seq(r,'grad',S);W=seq(r,'W',24*I).reshape(24,I)
      h=np.tanh(W@x+seq(r,'b',24))
      grad64=W[:,:S].T@((1-h*h)*seq(r,'o',24))
      err=float(abs(grad64-grad).max())
      assert err<2e-5
      audit['max_abs_grad_error']=max(audit['max_abs_grad_error'],err)
      J=seq(r,'J',S*n).reshape(S,n)
      eps=[];ds=[];truth=[]
      for j in range(C):
       plus,minus=next(pairs),next(pairs)
       for b,sgn in [(plus,1),(minus,-1)]:
        keycheck(b)
        assert int(b['index'])==j and int(b['sign'])==sgn
       e=seq(plus,'eps',n);eq(e@e,1)
       assert (e==seq(minus,'eps',n)).all() and plus['v0']==minus['v0']
       eps.append(e);ds.append((seq(plus,'ds',S)-seq(minus,'ds',S))/(2*amp))
       truth.append(math.fsum(gamma**h*(float(plus['v'+str(h)])-float(minus['v'+str(h)])) for h in range(L))/(2*amp))
      eps=np.stack(eps);ds=np.stack(ds);truth=np.array(truth)
      sl=slice(500,4000) if cal else slice(50*t-1500,50*t)
      measures={'V':pear(pred[sl],future[sl])}
      for line,suffix in [(J,''),(J[:,perm],'_shuf')]:
       Y=(line@eps.T).T
       measures['vel'+suffix]=similarity(Y[:,:3],ds[:,:3])
       measures['all'+suffix]=similarity(Y,ds)
      if not cal:
       near=J[:3].T@[x[-2],x[-1],.48*x[-1]]
       far=J.T@grad
       scores=dict(grad=eps@far,shuf=eps@far[perm],near=eps@near,mix=eps@(far+wr*near))
       for name,v in scores.items():
        measures[name+'_r']=pear(v,truth)
        measures[name+'_hit']=st.mean(1. if x*y>0 else 0. if x*y<0 else .5 for x,y in zip(v,truth))
       for j in range(C):
        a=next(direction);keycheck(a);eq(a['index'],j);eq(a['true'],truth[j])
        for name,v in scores.items():eq(a[name],v[j])
       a=next(checkpoints);keycheck(a)
       for name,v in measures.items():eq(a[name],v)
      points.append(measures)
     d={name:st.mean(x[name] for x in (points if cal or name in ('V','vel','all','vel_shuf','all_shuf') else points[1:])) for name in points[0]}
     a=next(seedfile)
     assert int(a['seed'])==seed and a['test']==field and int(a['profile'])==k
     for name,v in d.items():eq(a[name],v)
     byseed.append(d)
    if cal:
     for name in ('vel','all','V'):eq(grid[k][field+'_'+name],st.mean(x[name] for x in byseed))
    else:
     out=audit['recomputed'][field]={}
     for name,ref in summary['fields'][field].items():
      x=[s[name] for s in byseed];null=.5 if name.endswith('_hit') else 0.
      m=dict(mean=st.mean(x),p_null=pval([a-null for a in x]))
      ok=m['mean']>{'V':.2,'all':.50,'vel':.35}.get(name,null) and m['p_null']<=.05
      if name.startswith('grad') or name in ('vel','all'):
       col=name.replace('grad','shuf') if name.startswith('grad') else name+'_shuf'
       y=[s[col] for s in byseed]
       m.update(shuffled=st.mean(y),p_shuf=pval([a-b for a,b in zip(x,y)]))
       ok=ok and m['mean']>m['shuffled'] and m['p_shuf']<=.05
       if name.startswith('grad'):m.update(p_vs_near=pval([s[name]-s[name.replace('grad','near')] for s in byseed]))
      if not name.startswith(('near','mix')):
       m.update(passed=ok);passed=passed and ok
      assert set(m)==set(ref)
      for z,v in m.items():eq(ref[z],v)
      out[name]=m
   assert next(pairs,None)==next(snap,None)==None
  assert next(seedfile,None) is None
 assert next(checkpoints,None)==next(direction,None)==None
 margins=[min(float(r[t+'_'+m])-q for t in ('rear','crawler') for m,q in [('vel',.35),('all',.50),('V',.20)]) for r in grid]
 for r,val in zip(grid,margins):eq(r['margin'],val)
 assert margins.index(max(margins))==mid and passed==summary['pass']==False
 assert summary['stage2']=='unopened' and not list(R.glob('exam*')) and not Path('frozen.sha256').exists()
 assert holm([.04,.01,.03])==[.06,.03,.06] and mcnemar(0,6)==.03125 and mcnemar(3,3)==1
 assert summary['holm']==holm([])
 audit.update(gate1_pass=passed,holm_tests=0,holm_status='not applicable - blind set sealed',selected=mid)
 return audit

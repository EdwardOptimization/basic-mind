from pathlib import Path
import numpy as np, scipy.stats as st,csv,json
R=Path('results');A=Path('../e4_0_causal_fork_and_rank_audit/results')
names=['Historical','Baseline','Fixed','Multi','Shoot','Combo','Det','OrdFixed','OrdMulti','OrdShoot','OrdCombo']
def read(name,n):
 if name in ['CPU','Historical']:
  return np.loadtxt(A/(('CPU' if name=='CPU' else 'Warp')+f'Long{n}.csv'),skiprows=1,delimiter=',')[:,3:].reshape(32,8,22)
 return np.load(R/f'{name}{n}.npz')['r']
def scores(a):
 ok=a[:,:,10]==0
 v=ok*a[:,:,6]
 mean=v.mean(1)
 return dict(pure_mean=mean,S=.4*mean+.4*np.median(v,1)+.2*np.quantile(v,.25,axis=1)+2*(ok*a[:,:,7]).mean(1)+.25*(ok*a[:,:,13]).mean(1))
def safe(a,n):
 return ~(a[:,:,[1,2,3,20,18,10,11]]!=0).any(2)&((a[:,:,4]<=200)|(n==6))
def rank(x):return np.argsort(np.argsort(-x,kind='stable'))+1
def metrics(x,y):
 h=lambda k:int(((rank(x)<=k)&(rank(y)<=k)).sum())
 rho=st.spearmanr(x,y).statistic
 return dict(rho=rho,tau=st.kendalltau(x,y).statistic,r=st.pearsonr(x,y).statistic,hit8=h(8),hit3=h(3),recall8=h(8)/8,recall3=h(3)/3,passed=bool(rho>=.60 and h(8)>=5),ideal=bool(rho>=.75 and h(8)>=6))
def table(name,rows):
 with (R/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summary():
 rows=[];ranks=[];split=[];safety=[];repeats=[]
 for n in (8,6):
  c=read('CPU',n);gold=scores(c)
  for key in gold:
   split.append(dict(n=n,metric=key,**metrics(scores(c[:,:4])[key],scores(c[:,4:])[key])))
  for name in names:
   if name!='Historical' and not (R/f'{name}{n}.json').exists():continue
   a=read(name,n);s=scores(a)
   u=safe(a[:,:8],n);v=safe(c,n);bad=u&~v;fall=c[:,:,10]>0;gf=a[:,:8,10]>0
   speed=None if name=='Historical' else json.load(open(R/f'{name}{n}.json'))['throughput']
   safety.append(dict(n=n,name=name,safe=int(u.sum()),false=int(bad.sum()),conditional=bad.sum()/u.sum(),unconditional=bad.mean(),false_fall=int((u&fall).sum()),fall_miss=int((~gf&fall).sum()),cpu_fall=int(fall.sum()),gpu_fall=int(gf.sum()),all_falls=int(a[:,:,10].sum()),all_lives=a.shape[1]*32,throughput=speed))
   for key in s:
    rows.append(dict(n=n,name=name,metric=key,**metrics(s[key],gold[key])))
    for i in range(32):
     ranks.append(dict(n=n,name=name,metric=key,id=i,cpu=gold[key][i],gpu=s[key][i],cpu_rank=int(rank(gold[key])[i]),gpu_rank=int(rank(s[key])[i])))
   if name in ['Baseline','Multi','Combo','OrdMulti','OrdCombo']:
    other={'Baseline':'Historical','Multi':'Fixed','Combo':'Shoot','OrdMulti':'OrdFixed','OrdCombo':'OrdShoot'}[name]
    b=read(other,n)
    for key in s:
     repeats.append(dict(n=n,left=name,right=other,metric=key,changed_lives=int((a[:,:8]!=b).any(2).sum()),changed_falls=int((gf!=b[:,:,10]).sum()),**metrics(scores(a[:,:8])[key],scores(b)[key])))
 table('rankings',ranks);table('metrics',rows);table('safety',safety);table('split',split);table('repeat',repeats)
 gates={k:{m:len([x for x in rows if x['name']==k and x[m]])==4 for m in ['passed','ideal']} for k in names}
 byseed=[]
 for n in [8,6]:
  gold=read('CPU',n)
  for name in ['CPU']+names:
   if name not in ['CPU','Historical'] and not (R/f'{name}{n}.json').exists():continue
   a=read(name,n)
   for j in range(a.shape[1]):
    x=a[:,j,:];mask=10 if n==8 else [10,2,40,32,10,8,40,32][j%8]
    misses=None if j>=8 else int((safe(x[:,None,:],n)[:,0]&(gold[:,j,10]>0)).sum())
    byseed.append(dict(n=n,name=name,seed=j+1,mask=mask,healthy_distinct=len(np.unique(x[:,0])),prefix_falls=int((x[:,21]>0).sum()),healthy_awake=int((x[:,1]>0).sum()),falls=int(x[:,10].sum()),safe_but_cpu_fell=misses))
 table('by_seed',byseed)
 warnings={}
 for file in ['closed','duplicate','ordered']:
  raw=Path('logs',file).read_text()
  warnings[file]={k:raw.count(k+' iterations limit reached') for k in ['solver','linesearch']}
 openstats=list(csv.DictReader(open(R/'open_stats.csv')))
 duplicates=list(csv.DictReader(open(R/'duplicates.csv')))
 configs={n:json.load(open(R/f'config{n}.json')) for n in [6,8]}
 json.dump(dict(by_seed=byseed,warnings=warnings,open_stats=openstats,duplicates=duplicates,configs=configs,metrics=rows,safety=safety,split=split,paired=repeats,gates=gates),open(R/'summary.json','w'),indent=2)
 for r in rows+split:print(r['n'],r.get('name','split'),r['metric'],round(r['rho'],3),r['hit8'])
if __name__=='__main__':summary()

import numpy as np,csv,json
from pathlib import Path
def pure(a):return a[...,6]*(1-a[...,10])
def pair():
 p=np.load('raw/paired.npz')
 c=p['cpu'];g=p['gpu']
 return p['seeds'],c,g
def interval(x):
 j=np.random.default_rng(847355).integers(len(x),size=(50000,len(x)))
 return np.quantile(x[j].mean(1),[.025,.975])
def curve():
 v=np.load('raw/validation.npz')
 a=pure(v['metrics'])
 return v['ids']*768,a[:48],a[48:-1],a[-1]
def bench():
 return list(csv.DictReader(open('results/speed_bench.csv')))
def export():
 n,z,centers,sel=curve()
 with open('results/scaling.csv','w',newline='') as f:
  w=csv.writer(f)
  w.writerow(['source','lives','mean','median',*[str(i) for i in range(17,25)]])
  w.writerow(['prior48',0,z.mean(),np.median(z),*z.mean(0)])
  for x,y in zip(n,centers):w.writerow(['center',x,y.mean(),np.median(y),*y])
  w.writerow(['selected',n[-1],sel.mean(),np.median(sel),*sel])
if __name__=='__main__':
 s,c,g=pair();x=pure(c);y=pure(g)
 print(s,x,y)
 print('MAE',abs(y-x).mean(),'paired bootstrap',interval(y-x),'r',np.corrcoef(x,y)[0,1])

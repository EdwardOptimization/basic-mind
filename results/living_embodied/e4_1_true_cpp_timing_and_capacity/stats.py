from study import *
def paired(rows,tag,a,i,b,j,k):
 x=datafor(rows,a,k,i);y=datafor(rows,b,k,j)
 d=x[0]-y[0]
 return dict(block=tag,X=a,repX=i,Y=b,repY=j,group=groups[k],n=len(d),success_delta=int(x[1].sum()-y[1].sum()),
  gained=(x[1]&~y[1]).sum(),lost=(y[1]&~x[1]).sum(),pp=100*(x[1].mean()-y[1].mean()),mean=d.mean(),median=np.median(d),
  positive=(d>0).sum(),adjusted=(x[4]-y[4]).mean(),low_delta=int(x[2].sum()-y[2].sum()))
def compute():
 dec=json.loads(Path('results/decision.json').read_text())
 arms=dec['arms'];champ=dec['champion']
 pairs=[];summ=[]
 for tag in ['main','confirm']:
  rows=read(f'results/{tag}.csv')
  cases=list(dict.fromkeys((r['arm'],int(r['rep'])) for r in rows))
  for a,i in cases:
   for k in range(3):
    p,o,l,h,f,fall=datafor(rows,a,k,i)
    summ.append(dict(block=tag,arm=a,rep=i,group=groups[k],n=len(o),success=o.sum(),mean=p.mean(),median=np.median(p),q25=np.quantile(p,.25),q75=np.quantile(p,.75),
     adjusted=f.mean(),low=l.sum(),unsafe=h.sum(),falls=fall.sum()))
  if tag=='main':
   for x in arms:
    for y in arms:
     if x==y:continue
     for i in range(3):
      for k in range(3):pairs.append(paired(rows,tag,x,i,y,i,k))
   extra=[(a,repof(a),b,-1) for a in arms for b,i in cases if i==-1]
  else:extra=[(champ,dec['rep'],b,i) for b,i in cases if b!=champ]
  for x,i,y,j in extra:
   for k in range(3):pairs.append(paired(rows,tag,x,i,y,j,k))
 write('results/paired.csv',pairs);write('results/summary.csv',summ)
 z=read('results/fork.csv');pz=[]
 for a in arms:
  r=[x for x in z if x['arm']==a]
  get=lambda key:np.array([float(x[key]) for x in r])
  d=get('diff')
  pz.append(dict(arm=a,rep=repof(a),n=len(d),P=get('P').mean(),Z=get('Z').mean(),mean=d.mean(),median=np.median(d),
   positive=(d>0).sum(),negative=(d<0).sum(),ties=(d==0).sum()))
 write('results/pz.csv',pz)
if __name__=='__main__':compute()

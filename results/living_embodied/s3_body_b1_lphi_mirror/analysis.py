import math,csv,io
from exam import *
def exact(v):
 v=v[v!=0]
 a=abs(v)
 ranks=[1+2*int((a<r).sum())+int((a==r).sum()) for r in a]
 k=sum(r for r,y in zip(ranks,v) if y>0)
 tail=min(k,sum(ranks)-k)
 dp=[1]+[0]*tail
 for r in ranks:
    for j in range(tail,r-1,-1):dp[j]+=dp[j-r]
 return len(v),min(1.,2*sum(dp)/2**len(v))
def table(rows):
 s=io.StringIO()
 w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
 w.writeheader();w.writerows(rows)
 return s.getvalue()
def metrics(x):
 return dict(K=x[...,0],stop=x[...,1],U=x[...,2],early=x[...,3],late=x[...,4],
    re_early=x[...,5],re_late=x[...,6],cos6=x[...,7],strict=x[...,8],ATP=x[...,9],
    X_mm_s=x[...,10:12].mean(-1)*1000,Y_mm_s=x[...,12:14].mean(-1)*1000,yaw=x[...,14:16].mean(-1),
    fwd_r=x[...,16],inv_r=x[...,17],surp_pre=x[...,20],surp_post=x[...,21],sigma_pre=x[...,22],sigma_post=x[...,23],
    wake=np.divide(x[...,23],x[...,22],out=np.zeros_like(x[...,23]),where=x[...,22]>0),
    cut_pre=x[...,24],cut_late=x[...,25],live_pre=x[...,26],live_late=x[...,27])
def life(body):
 m={label:metrics(np.load(f'raw/{body}_{label}.npz')['x']) for label in modes}
 for label,ctrl in [('Plastic','NoHeal'),('MirrorOff','MirrorOff_NoHeal')]:
    x=m[label];c=m[ctrl]
    for key in ['K','early','stop','late','re_early','re_late']:assert np.isfinite(x[key]).all()
    for key in ['K','stop','cos6','strict','ATP']:same(x[key],c[key])
    x['DiD']=(x['late']-x['early'])-(world_delta(c))
    x['re_gain']=x['re_late']-x['re_early']
    x['shock']=x['surp_post']-x['surp_pre']
    x['sigma_delta']=x['sigma_post']-x['sigma_pre']
    x['norm_delta']=(x['cut_late']-x['cut_pre'])-(x['live_late']-x['live_pre'])
 return m
def world_delta(c):return c['late']-c['early']
def tables():
 paired=[];summary=[];per=[];hands=[]
 def test(name,v):
    assert v.shape[0]==3 and np.isfinite(v).all()
    z=v.mean(0)
    n,p=exact(z)
    paired.append(dict(test=name,n=len(z),nonzero=n,mean=z.mean(),median=np.median(z),positive=int((z>0).sum()),p=p,holm=None))
 for b in bodies:
    m=life(b);x=m['Plastic']
    for mode,vals in m.items():
        start=3 if mode.startswith('MirrorOff') else 0
        for i in range(start,6,3):
            summary.append(dict(body=b,mode=mode,arm=names[i][0],**{k:v[i-start:i-start+3].mean() for k,v in vals.items()}))
        for i in range(start,6):
            per.append(dict(body=b,mode=mode,line=names[i],**{k:v[i-start].mean() for k,v in vals.items()}))
    for k in ['K','cos6','strict','stop','U','ATP','late','DiD','re_late']:
        test(f'{b}.BA.{k}',x[k][3:]-x[k][:3])
    h=m['Heavy']['K']
    test(b+'.BA.Heavy',h[3:]-h[:3])
    for i,l in enumerate('AB'):
        s=slice(i*3,i*3+3)
        for k in ['DiD','re_gain']:test(f'{b}.{l}.{k}',x[k][s])
        test(f'{b}.{l}.Heavy',h[s]-x['K'][s])
        for ctrl in ['NoPlastic','WrongIntent','DoubleScale']:test(f'{b}.{l}.{ctrl}',x['K'][s]-m[ctrl]['K'][s])
    for k in ['K','DiD']:test(f'{b}.B.Off_{k}',x[k][3:]-m['MirrorOff'][k])
    for k in ['shock','sigma_delta','norm_delta']:test(f'{b}.B.{k}',x[k][3:])
 for b in ['hand16','hand24']:
    x=np.load('raw/'+b+'.npz')['x']
    test(b+'.BA.K',x[3:,:,0]-x[:3,:,0])
    for i in range(6):
        hands.append(dict(body=b,line=names[i],K=x[i,:,0].mean(),**{k:x[i,:,j].mean() for j,k in enumerate(['X','Y','Z','cos6','strict'],1)}))
 assert len(paired)==83
 limit=0
 for i,r in enumerate(sorted(paired,key=lambda r:r['p'])):
    limit=max(limit,min(1.,(len(paired)-i)*r['p']))
    r['holm']=limit
 return {f'results/{k}.csv':table(rows) for k,rows in [('paired_holm',paired),('locomotion',summary),('by_line',per),('hands',hands)]}
if __name__=='__main__':
 for p,s in tables().items():Path(p).write_text(s)

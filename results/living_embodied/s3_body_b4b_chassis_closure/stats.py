import csv,io
from gate import *
def wilcoxon(x):
 x=x[x!=0];n=len(x)
 ranks=[2*int((abs(x)<abs(t)).sum())+int((abs(x)==abs(t)).sum())+1 for t in x]
 pos=sum(r for r,t in zip(ranks,x) if t>0)
 w=min(pos,sum(ranks)-pos)
 counts=[1]+[0]*w
 for r in ranks:
    for j in range(w,r-1,-1):counts[j]+=counts[j-r]
 return n,w/2,min(1.,2*sum(counts)/2**n)
def readout(r):
 x=r['plastic'];f=r['noheal']
 a=dict(K=x[...,0]*1000,stop=x[...,1]*1000,stop_full=x[...,27]*1000,neutral=r["neutral"][...,7],U=x[...,2],U_5700=x[...,31],drop=x[...,6],lift=x[...,7],cos6=x[...,8],ATP=x[...,9],
        air_ms=x[...,26]*1000,air_rate=(x[...,26]>0),lift_air_rate=(x[...,26]>0)&(x[...,7]>0))
 for j,key in enumerate(['X','Y','Yaw']):
    a[key]=x[...,10+j*2:12+j*2].mean(-1)*(1000 if j<2 else 5)
 for j,key in enumerate(['Xp','Xm','Yp','Ym','Yawp','Yawm']):a[key]=x[...,10+j]*(1000 if j<4 else 5)
 for key in ('heavy','slope'):
    a[key]=r[key][...,0]*1000
    a[key+'_U']=r[key][...,2]
 for key,l in [('inj',3),('re',24)]:
    for tag,m in [('',x),('_no',f)]:
        a[key+tag+'_early']=m[...,l]*1000
        a[key+tag+'_late']=m[...,l+1]*1000
    a[key+'_DiD']=((x[...,l+1]-x[...,l])-(f[...,l+1]-f[...,l]))*1000
 c=r['cut'];h=r['sham']
 b=dict(fwd_r=x[3:,...,16],inv_r=x[3:,...,17],pre=c[...,20],post=c[...,21],sham=h[...,21],
        jump=(c[...,21]-c[...,20])-(h[...,21]-h[...,20]))
 for key in ['noplastic','wrong','double','off']:b[key]=r[key][...,0]*1000
 return a,b

def contrasts(a,b):
 for key in ('K','stop','drop','lift','inj_DiD','heavy','slope'):
    yield 'B-A/'+key,(a[key][3:]-a[key][:3]).mean(0)
 for j,arm in enumerate('AB'):
    take=slice(3*j,3*j+3)
    yield arm+"/lift-neutral",(a["lift"][take]-a["neutral"][take]).mean(0)
    for k in ('inj_DiD','re_DiD'):yield arm+'/'+k,a[k][take].mean(0)
    for k in ('heavy','slope'):yield arm+'/'+k+'-K',(a[k][take]-a['K'][take]).mean(0)
 for k in ('noplastic','wrong','double','off'):yield 'B/K-'+k,(a['K'][3:]-b[k]).mean(0)
 for k in ('fwd_r','inv_r','jump'):yield 'B/'+k,b[k].mean(0)

def tables(bodies):
 rows=[];desc=[]
 for name in bodies:
    a,b=readout(unpack('raw/exam_'+name+'.npz'))
    for key,x in contrasts(a,b):
        assert x.shape==(32,) and np.isfinite(x).all()
        rows.append([name,key,32,x.mean(),np.median(x),*wilcoxon(x)])
    for j in range(2):
        for i in [0,1,2,None]:
            idx=slice(3*j,3*j+3) if i is None else 3*j+i
            row={'body':name,'arm':'AB'[j],'seed':'all' if i is None else lines[i][1]}
            row.update({k:v[idx].mean() for k,v in a.items()})
            if j:row.update({k:(v if i is None else v[i]).mean() for k,v in b.items()})
            desc.append(row)
 assert len(rows)==72
 adj=0
 for k,row in enumerate(sorted(rows,key=lambda r:r[-1])):
    adj=max(adj,min(1.,(len(rows)-k)*row[-1]))
    row.extend([adj,int(adj<=.05)])
 out=io.StringIO()
 w=csv.writer(out,lineterminator='\n')
 w.writerow(['body','endpoint','worlds','mean','median','nonzero','W','p_exact','p_Holm','reject'])
 w.writerows(rows)
 summary=io.StringIO()
 w=csv.DictWriter(summary,fieldnames=list(desc[-1]),lineterminator='\n')
 w.writeheader();w.writerows(desc)
 return {'paired_holm':out.getvalue(),'summary':summary.getvalue()}

def write(bodies,replay=False):
 for k,txt in tables(bodies).items():
    path=Path('results/'+k+'.csv')
    if replay:assert path.read_text()==txt
    else:path.write_text(txt)

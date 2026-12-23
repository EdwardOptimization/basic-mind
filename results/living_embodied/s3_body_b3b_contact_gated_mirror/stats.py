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
def tests(bodies):
 rows=[]
 for name,n in bodies.items():
    r=unpack('raw/exam_'+name+'.npz')
    def gain(k):return r[k][...,4]-r[k][...,3]
    values={'K14' if n>=16 else 'K_bal':r['intact'][...,5 if n>=16 else 0],
            'DiD':gain('plastic')-gain('noheal')}
    if n<16:values['heavy']=r['heavy'][...,0]
    for key,v in values.items():
        x=(v[3:]-v[:3]).mean(0)
        rows.append([name,key,len(x),x.mean(),np.median(x),*wilcoxon(x)])
 assert len(rows)==19
 adj=0
 for k,row in enumerate(sorted(rows,key=lambda r:r[-1])):
    adj=max(adj,min(1.,(len(rows)-k)*row[-1]))
    row.extend([adj,int(adj<=.05)])
 out=io.StringIO()
 w=csv.writer(out,lineterminator='\n')
 w.writerow(['body','endpoint','worlds','mean_B_minus_A','median_B_minus_A','nonzero','W','p_exact','p_Holm','reject'])
 w.writerows(rows)
 return out.getvalue()
def readout(r,n):
 x=r['intact'];p=r['plastic'];f=r['noheal']
 k=5 if n>=16 else 0
 a=dict(K=x[...,k],K3=x[...,0],strict=x[...,4],life=x[...,2],read_hold=x[...,7],ATP=x[...,9],cos6=x[...,3])
 for j,key in enumerate(['Xp','Xm','Yp','Ym','Zp','Zm']):a[key]=x[...,10+j]
 for j,key in enumerate(['X','Y','Z']):a[key]=x[...,10+j*2:12+j*2].mean(-1)
 if n<16:
    a.update(X_mm_s=a['X']*1000,Y_mm_s=a['Y']*1000,Yaw_rad_s=a['Z']/.2,stop_rms=x[...,1],heavy=r['heavy'][...,0],
        heavy_U=r['heavy'][...,2],heavy_strict=r['heavy'][...,4],reEarly=p[...,35],reLate=p[...,36],reNoHealEarly=f[...,35],reNoHealLate=f[...,36])
 else:
    a.update(diag=x[...,8],flip=x[...,6],flipStrict=x[...,6]*x[...,4],flipSegment=x[...,27])
    for j in range(8):a['D'+str(j)]=x[...,16+j]
 a.update(early=p[...,3],late=p[...,4],noEarly=f[...,3],noLate=f[...,4],inj_life=p[...,2],
          DiD=(p[...,4]-p[...,3])-(f[...,4]-f[...,3]))
 c=r['cut'];h=r['sham']
 b_extra=dict(WcutPre=c[...,24],WcutPost=c[...,25],WlivePre=c[...,26],WlivePost=c[...,27],WshamCutPost=h[...,25],WshamLivePost=h[...,27])
 b=dict(fwd=c[...,16],inv=c[...,17],pre=c[...,20],post=c[...,21],sham=h[...,21],surprise=c[...,21]-h[...,21],
    dead=c[...,25]-c[...,24],live=c[...,27]-c[...,26],shamDead=h[...,25]-h[...,24],shamLive=h[...,27]-h[...,26])
 b.update(b_extra)
 for key in ['noplastic','wrong','double','off']:b[key]=r[key][...,k]
 for key in ['fwd','inv','surprise','dead','live']:b[key+'_median']=b[key]
 return a,b
def summary(bodies):
 rows=[]
 for name,n in bodies.items():
    a,b=readout(unpack('raw/exam_'+name+'.npz'),n)
    for arm in range(2):
        for i in [0,1,2,None]:
            idx=slice(3*arm,3*arm+3) if i is None else 3*arm+i
            row={'body':name,'arm':'AB'[arm],'seed':'all' if i is None else lines[i][1]}
            row.update({key:v[idx].mean() for key,v in a.items() if 'flip' not in key or 'Cube' in name})
            if arm:
                row.update({key:(np.median if key.endswith('_median') else np.mean)(v if i is None else v[i]) for key,v in b.items()})
            rows.append(row)
 out=io.StringIO()
 w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
 w.writeheader();w.writerows(rows)
 return out.getvalue()
if __name__=='__main__':
 from sealed import bodies
 Path('results/paired_holm.csv').write_text(tests(bodies))
 Path('results/summary.csv').write_text(summary(bodies))

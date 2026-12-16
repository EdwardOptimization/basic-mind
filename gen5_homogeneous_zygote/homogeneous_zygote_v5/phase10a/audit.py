"""Hold the physics and steering fixed. Only the causal history in the diagnostic fit changes."""
from pin import *
from inference import test,holm
import tempfile, csv,io,subprocess as sp, numpy as np
H=(1,8,64,512)
def rows(z):
    s=io.StringIO()
    f=csv.DictWriter(s,fieldnames=list(z[0]),lineterminator='\n');f.writeheader();f.writerows(z)
    return s.getvalue()
def audit(tmp,n=24576,base=1520000000):
    exe=Path(tmp)/'history'
    physical=json.loads(sp.check_output([exe]))
    fd=Path(tmp)/'tape'
    text=sp.check_output([exe,str(n),str(fd),str(base)],text=True)
    raw=np.loadtxt(io.StringIO(text),delimiter=',',skiprows=1,dtype=np.int64)
    tape=np.fromfile(fd,'i2').reshape(-1,512,8);fd.unlink()
    assert len(tape)==len(raw)
    report=dict(physics=physical,n_fit=n//2,n_test=n//2,base=base,panels={},witnesses=[],contrasts=[],noiseless={})
    data=[]
    for m in [1,3,4]:
        ix=np.where(raw[:,1]==m)[0];all0=raw[ix];j=n//2
        a=all0[j:n];L,R=a[:,8],a[:,9]
        scores=dict(drift=a[:,7],periodic=a[:,10],cruise=a[:,11])
        for noise in [True,False]:
            b=tape[ix,:,(slice(0,4) if noise else slice(4,8))]
            y=all0[:j,9]-all0[:j,8]
            h0=0;buf=[];clean={}
            for h in (1,2,4,8,16,32,64,128,256,512):
                buf.append(b[:,512-h:512-h0].mean(1));h0=h
                if h not in H:continue
                q=np.concatenate(buf,axis=1)
                w=np.linalg.lstsq(q[:j],y,rcond=None)[0]
                pred=q@w
                val=np.where(pred[j:n]>0,R,L)
                if noise:scores['H'+str(h)]=val
                else:clean['H'+str(h)]=float(val.mean())
                if noise and h==512 and m>=3:
                    pairs=[]
                    for k in range(n,len(all0)):
                        x=all0[k];o=int(np.where(all0[:n,0]==x[0])[0][0])
                        if pred[o]*(all0[o,9]-all0[o,8])>0 and pred[k]*(x[9]-x[8])>0:pairs.append([o,k])
                    report['panels']['pairs_T'+str(m)]=dict(eligible=len(all0)-n,both_predicted=len(pairs))
                    if pairs:
                        for k in pairs[0]:
                            z=all0[k]
                            report['witnesses'].append(dict(zip(('seed','mode','side','central','left','right','startE','drift','L','R','periodic','cruise','feedL','feedR','upL','upR','match'),map(int,z)))|dict(predicted_delta=round(float(pred[k]),3),current=b[k,-1].tolist(),lagged_flux=b[k,:256].sum(0).tolist()))
            if not noise:report['noiseless'][str(m)]=clean
        scores['oracle']=np.maximum.reduce([L,R,scores['drift'],scores['periodic']])
        report['panels']['T'+str(m)]={k:float(v.mean()) for k,v in scores.items()}
        for u,v in [('H1','drift'),('H1','cruise'),('H1','periodic'),('H8','H1'),('H64','H8'),('H512','H64')]:
            if m>1:report['contrasts'].append(test(f'T{m}/{u}-{v}','history',scores[u]-scores[v]))
        for k,x in enumerate(a):
            data.append(dict(seed=int(x[0]),mode=m,left=int(L[k]),right=int(R[k]),**{u:int(v[k]) for u,v in scores.items()}))
    holm(report['contrasts'])
    report['pass']=all(q['pass'] for q in report['contrasts']) and len(report['witnesses'])==4
    return report,rows(data)
if __name__=='__main__':
    tmp=Path(sys.argv[1]);out,details=audit(tmp,*[int(a) for a in sys.argv[2:]])
    print(out['panels'],out['noiseless'])
    for r in out['contrasts']:print(r['name'],r['effect'],r['holm'])
    print(out['witnesses'][:2]);print(out['pass'])
    dump(tmp/'history_audit.json',out)
    (tmp/'history.csv').write_text(details)

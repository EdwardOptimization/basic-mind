"""Free-swimming, held-out window audit. Never linked to evolution."""
from pin import *
from inference import test,holm
import subprocess as sp, numpy as np,io
def audit(tmp,n=4096,base=1900000000):
    exe=Path(tmp)/'history'
    physical=json.loads(sp.check_output([exe]))
    flows={}
    for line in sp.check_output([exe,'hydraulics'],text=True).splitlines():
        m,q,g,a,b,t,k=map(int,line.split(','))
        flows[str(m)]=dict(abs_Q=q,sum_aperture=g,Pe_aggregate=q*512/g,peak_lag_min=a,peak_lag_max=b,peak_lag_mean=t/k,n=k)
    text=sp.check_output([exe,str(n),str(base)],text=True)
    raw=np.genfromtxt(io.StringIO(text),delimiter=',',names=True,dtype=np.int64)
    report=dict(physics=physical,transport=flows,n_test=n,base=base,panels={},contrasts=[],economics={})
    for m in [1,3,4]:
        sub=raw[raw['mode']==m]
        assert np.array_equal(sub['seed'],np.arange(len(sub))+base+100000*m)
        scores={k:sub[k] for k in sub.dtype.names[2:]}
        scores['oracle']=np.maximum.reduce(list(scores.values()))
        report['panels']['T'+str(m)]={k:float(v.mean()) for k,v in scores.items()}
        if m==1:continue
        for u,v in [('H1','drift'),('H1','wander'),('H1','periodic'),('H1','cruise'),('H8','H1'),('H64','H8'),('H512','H64')]:
            report['contrasts'].append(test(f'T{m}/{u}-{v}','history',scores[u]-scores[v]))
        diff=float((scores['H512']-scores['H1']).mean())
        report['economics'][str(m)]=dict(premium=diff,ratio_to_10a_extra_rent=diff/13081,
            passed=bool(max(scores['drift'].mean(),scores['wander'].mean())<500 and diff>=max(25000,2*13081)))
    holm(report['contrasts'])
    report['pass']=all(q['pass'] for q in report['contrasts']) and all(q['passed'] for q in report['economics'].values())
    return report,text
if __name__=='__main__':
    tmp=Path(sys.argv[1]);out,details=audit(tmp,*[int(a) for a in sys.argv[2:]])
    print(out['panels'],out['transport'])
    for r in out['contrasts']:print(r['name'],r['effect'],r['holm'])
    print(out['pass'])
    dump(tmp/'history_audit.json',out)
    (tmp/'history.csv').write_text(details)

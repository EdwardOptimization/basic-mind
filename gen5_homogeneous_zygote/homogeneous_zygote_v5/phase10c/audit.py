"""Nested pilot comparison. This executable is not linked into the genetic trials."""
from pin import *
from inference import test,holm
import subprocess as sp, numpy as np,io

def audit(tmp,n=1024,base=1830000000):
    exe=Path(tmp)/'history'
    physical=json.loads(sp.check_output([exe]))
    flows={}
    for line in sp.check_output([exe,'hydraulics'],text=True).splitlines():
        m,q,g,a,b,t,k=map(int,line.split(','))
        flows[str(m)]=dict(abs_Q=q,sum_aperture=g,Pe_aggregate=q*52/g,peak_lag_min=a,peak_lag_max=b,peak_lag_mean=t/k,n=k)
    calibration=1811000000
    table=np.loadtxt(io.BytesIO(sp.check_output([exe,'128',str(calibration)])),skiprows=1,delimiter=',',dtype=np.int64)
    args=[]; winners={}
    for h in [1,8,64,512]:
        available=table[table[:,0]<=h]
        best=available[available[:,4:].sum(1).argmax()]
        args+=list(map(str,best[:4]))
        winners[str(h)]=dict(candidates=len(available),kernel=best[:4].tolist(),means=(best[4:]/128).tolist())
    text=sp.check_output([exe,str(n),str(base),*args],text=True)
    raw=np.genfromtxt(io.StringIO(text),delimiter=',',names=True,dtype=np.int64)
    report=dict(physics=physical,transport=flows,n_test=n,base=base,panels={},contrasts=[],economics={},
        calibration=dict(n=128,base=calibration,columns='h w strength gain total_T3 total_T4',grid=table.tolist(),selection=winners))
    for m in (3,4):
        sub=raw[raw['mode']==m]
        assert len(sub)==n and np.array_equal(sub['seed'],np.arange(n)+base+100000*m)
        scores={k:sub[k] for k in sub.dtype.names[2:]}
        vals=report['panels']['T'+str(m)]={k:float(v.mean()) for k,v in scores.items()}
        for u,v in [('H8','H1'),('H64','H8'),('H512','H64')]:
            report['contrasts'].append(test(f'T{m}/{u}-{v}','history',scores[u]-scores[v]))
        short=vals['H64']-vals['H8'];long=vals['H512']-vals['H64']
        reverse={k:vals[k]/11 for k in vals if k.startswith('reverse')}
        world,body=[max(vals[k+str(i)] for i in range(16)) for k in ['world','body']]
        # 10B accounting reference. Actual incremental tissue costs checked separately.
        report['economics'][str(m)]=dict(premium=short+long,medium=short,long=long,
            reverse=reverse,max_world=world,max_body=body,
            passed=bool(vals['drift']==0 and max(vals['wander'],vals['periodic'])<1000 and
              max(world,body)<1500 and min(reverse.values())>=.25 and short>=20000 and long>=15000))
    holm(report['contrasts'])
    report['pass']=all(q['pass'] for q in report['contrasts']) and all(q['passed'] for q in report['economics'].values())
    return report,text
if __name__=='__main__':
    tmp=Path(sys.argv[1]);out,details=audit(tmp,*[int(a) for a in sys.argv[2:]])
    print(out['economics'],out['transport'])
    for r in out['contrasts']:print(r['name'],r['effect'],r['holm'])
    print(out['pass'])
    dump(tmp/'history_audit.json',out)
    (tmp/'history.csv').write_text(details)

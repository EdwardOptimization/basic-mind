import runtime,json,itertools
from pathlib import Path
import numpy as np
from streams import schedule
def read(s):return json.loads(Path('results/'+s+'.json').read_text())
def check():
    a,b=read('native_gate'),read('gpu_gate')
    rows=[]
    for o,n in itertools.product(['Sphere','RoundedCube','CapsuleObj'],(16,20)):
        key=o+str(n)
        r=a[key];v=b[key];st=r[0]
        assert st['contacts']==n//4 and st['U']==1 and len(r)==35
        assert all(t['iterations']<24 and t['peak_constraints']<=160 and t['warning_bits']==0 and t['U']==1 for t in r)
        assert all(t['rank']==3 and min(t['std'])>.6 and t['U']==1 and not t['warning_bits'] for t in r[1:3]+v['streams'])
        rest=np.max(abs(np.asarray(st['K'])))
        jitter=np.max(abs(np.mean([t['K'] for t in r[3:]],axis=0)))
        assert max(rest,jitter)<.02
        p=v['peaks']
        assert p[0]<=48 and p[1]<=160 and p[2]==p[3]==0 and p[4]<24 and v['ticks']==7500
        rows.append(dict(case=key,fingers=st['contacts'],rest=rest,jitter=jitter,peaks=p))
    for g in range(1,91):
        s=schedule(188000+g)
        assert (np.bincount(s[:12])==2).all() and (np.bincount(s[12:])==3).all()
    inj=read('injury')
    assert all(t['max_abs']==0 and t['repaired'] for t in inj)
    assert sum(t['substep_joint_checks'] for t in inj)==40000
    m=read('math')
    d=read("fp64_math")
    assert len(d)==12 and all(r["max_action"]<1e-12 and r["perm"]==r["gpu_perm"]==r["v_all_state"]==0 and r["scale"]<.01 and r["spread"]<1e-10 for r in d)
    assert len(m)==12 and all(r['perm']==r['gpu_perm']==r['v_all_state']==0 and r['max_action']<1e-5 and r['scale']<.01 and r['spread']<1e-10 for r in m)
    assert read('static')==[dict(steps=1,contacts=0,warnings=0)]*6
    return dict(fp64=max(r["max_action"] for r in d),cases=rows,injury=40000,max_action=max(r['max_action'] for r in m),scale=max(r['scale'] for r in m),spread=max(r['spread'] for r in m))
if __name__=='__main__':
    q=check();print(q);Path('results/gate0.json').write_text(json.dumps(q,indent=2))

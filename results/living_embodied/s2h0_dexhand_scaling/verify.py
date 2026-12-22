"""Gate 0 evidence only. Never touch the sealed body or start a training process."""
import runtime
import sys,os
from pathlib import Path
os.chdir(runtime.ROOT)
PY=runtime.ROOT.parents[2]/'.venvs/gpu_physics/bin/python'
if Path(sys.prefix)!=PY.parent.parent:
    os.execv(str(PY),[str(PY),'-B',__file__])
import subprocess,json,ctypes as ct
import numpy as np
import physics,gates,coverage
assert __debug__
def read(k):
    return json.loads(Path(f'results/{k}.json').read_text())
def verify():
    seal=read('static')
    assert seal==dict(steps=1,nu=24,nv=30,contacts=0,penetration=False,warnings=0)
    assert Path('hand24.sha256').read_text().split()[1]=='raw/hand24.xml'
    for n in (16,20):
        for kind in ('native','warp','optwarp','fusedwarp'):
            tag=f'{kind}{n}'
            rec=read(tag)
            log=np.load(f'raw/{tag}.npz')['log']
            assert log.shape==(2,36000,12) and np.isfinite(log).all()
            if kind=='native':
                assert np.array_equal(physics.native(n),log)
                assert rec['injury']==physics.injury(n)
            for r,d in zip(rec['streams'],log):
                x=d[200:,:6].astype('d')
                x-=x.mean(0)
                C=x.T@x/(len(x)-1)
                np.testing.assert_allclose(C,r['covariance'],rtol=1e-10,atol=1e-14)
                np.testing.assert_allclose(np.sqrt(C.diagonal()),r['std'])
                assert np.linalg.matrix_rank(C)==r['rank']==6
                inside=(np.linalg.norm(d[:,6:8],axis=1)<.085)&(d[:,8]>.015)&(d[:,8]<.135)
                assert r['U']==inside.mean()>.98
                assert int(np.bitwise_or.reduce(d[:,11].astype(int)))==r['warning_bits']
                if tag!='optwarp16':assert r['warning_bits']==0
    assert read('optwarp16')['overflow_bits']==4
    subprocess.run(['bash','build.sh','tests','independent'],check=True)
    math,raw,cases=gates.tests(gates.genes(),ct.CDLL(str(runtime.ROOT/'tmp/independent.so')))
    evidence=np.load('raw/math.npz')
    for k,v in raw.items():assert np.array_equal(evidence[k],v),k
    for ii,n in enumerate((16,20,24)):
        for i,b in enumerate(raw[f'cpu{n}']):
            pred=evidence[f'gpu{n}'][i]
            e=np.abs(pred[:,:n]-b[:,:n]).max()
            assert e<1e-5 and np.array_equal(pred[:,n],b[:,37])
            row=math['groups'][len(cases)*ii+i]
            row.update(max_abs_action=float(e),active_mismatch=0,active_max=int(b[:,37].max()))
            assert row['perm']<1e-15 and max(map(max,row['scale_relL2_self_target_E'].values()))<.01
    assert math==read('math') and 0<min(math['local_total']) and math['spread']<1e-10
    subprocess.run(['bash','build.sh','recruitment','fresh'],check=True)
    assert coverage.check(ct.CDLL(str(runtime.ROOT/'tmp/fresh.so')))==read('recruitment')
    print('Native traces, CPU symmetry, stored Warp actions and raw physical covariances verified.')
if __name__=='__main__':
    verify()
def check_preflight():
    d=read('gate0_preflight')
    for family,tag,L in [('baseline','bench',375),('optimized','fusedbench',8900)]:
        costs=[]
        for w in [1024,2048,4096,8192,16384]:
            minute60=0.
            for n in [16,20]:
                r=read(f'{tag}{n}_{w}')
                assert r in d[family] and r['W']==w and r['n']==n
                assert 0<r['memory_MiB']<r['total_MiB'] and r['U']>.98 and r['brain_finite']
                assert r['peak_constraints']<r['njmax'] and r['peak_global_contacts']<r['naconmax']
                assert not (r['brain_flags'] or r['overflow_bits'] or r['nonfinite'])
                seconds=sum(r['seconds'])
                assert abs(4*L*w/seconds/1e6-r['Msteps_s'])<1e-10
                minute60+=seconds*(16384/w)*(9000/L)
            costs.append(minute60)
        np.testing.assert_allclose(costs,[v['minutes_60'] for v in d['budget'][family]],rtol=1e-12)
    assert abs(min(costs)-d['budget']['best']['minutes_60'])<1e-10
    assert 75<min(costs)<=90 and d['status']=='STOP_BUDGET_GAP'
    assert d['gates']==dict(physics=True,mathematics=True,bench_integrity=True,automatic_budget=False)
    assert not any(d[k] for k in ('generations_started','blind_trials','champions'))
    assert read('math')==d['math']
    for k,v in d['physics'].items():assert v==read(k)
    assert read('static')==d['hand24_static']
    assert not any(Path(f).exists() for f in ('LOCK.initial.md','LOCK.md','champion.sha256','frozen.sha256','initial.sha256'))
    print('Gate 0 evidence verified. Scientific decision remains STOP_BUDGET_GAP.')
if __name__=='__main__':check_preflight()

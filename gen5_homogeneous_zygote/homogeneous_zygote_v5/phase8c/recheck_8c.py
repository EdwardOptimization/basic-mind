"""Network-free Phase 8C verification. Writes temporary builds only, never results."""
import argparse, os, sys, tempfile, time, hashlib, json, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
BEGIN=time.monotonic()
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError("Run without -O to enable all verification guards")
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
os.environ['OMP_WAIT_POLICY']='PASSIVE'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
from pin import SRC,OUT,ROOT,sha,snapshot
import seal, fixtures, engineering, checks, photon
from protocol import BASE,authorized
from pedigree import validate,canary,read_json,DNAS
from benchmark import independent
from design import layout,tape,load,audit
from stats import outputs
from supplemental import descriptive

def inventory(readonly):
    if readonly:
        num=seal.verify()
        print('manifest and modes',num,flush=True)
    assert (OUT/'upstream.before.json').read_bytes()==(OUT/'upstream.after.json').read_bytes()
    assert snapshot()==read_json(OUT/'upstream.before.json')
    assert (SRC/'poisson.inc').read_text()==photon.build()
    assert checks.schedule_audit()==8192
    fixtures.verify()
    rec=validate()
    assert rec['scored']==3145728 and rec['common']['delta']==0
    assert all(0<n<=rec['scheduled_steps_per_arm'] for n in rec['live_steps'])
    for label,trace in [('local','local'),('a100','cloud')]:
        text=(OUT/f'logs/{label}_evolution.log').read_text()
        run=read_json(OUT/f'selection/{trace}/receipt.json')
        assert json.loads(text.splitlines()[0])['probe']==run['probe']
        assert 'gen 127 secs' in text and len(run['ticks'])==128
    assert 'RESULT8C' in (OUT/'logs/a100_evolution.log').read_text()
    return rec

def recompute():
    d=authorized()
    p=layout(d,BASE)
    raw=(OUT/'worlds.i64').read_bytes()
    y=load(raw,p)
    assert tape(y)==raw
    checks.trials(y,p)
    stats=outputs(d,p,y)
    result=checks.science_check(stats)
    stats.update(descriptive(y,d,p))
    assert set(stats)==set(file.name for file in (OUT/'score').iterdir())
    for k,text in stats.items():assert (OUT/'score'/k).read_bytes()==text.encode('utf8'),k
    witness=read_json(OUT/'primary.json')
    for k,v in audit(y,p).items():assert witness[k]==v
    return result

def main(full,readonly):
    with tempfile.TemporaryDirectory(prefix='check-8c-') as temp:
        tmp=Path(temp)
        with ThreadPoolExecutor(max_workers=3) as jobs:
            files=jobs.submit(inventory,readonly)
            score=jobs.submit(recompute)
            build=jobs.submit(engineering.generate,tmp) if full else None
            g=score.result()
            print('Holm',g['holm_hits'],'/',g['family'],'required',g['required_hits'],'/',g['required'],
                  'science_conjunction',g['science_conjunction'],flush=True)
            if full:
                b=build.result()
                import live_latency
                print("dense evolving state p95",live_latency.verify(tmp),"us",flush=True)
                u=json.loads(subprocess.check_output([b['unit']],text=True))
                assert u==read_json(OUT/'development/unit.json')
                latest=engineering.evidence(b)
                archived=read_json(OUT/'engineering.json')
                for k,v in latest.items():assert archived[k]==v
                for v in archived['activation'].values():
                    assert v[1]['N_max']==256 and v[1]['p95_ns']<1500000
                count=canary(b['pool'])
                assert count==1824
                print('4096 full pools; 3 backends; refreshed',count,'scalar canaries; elapsed',
                      round(time.monotonic()-BEGIN,3),flush=True)
                # Re-evaluate the identical sealed input, without creating an opening lock.
                d,p,y,sec=independent(b['trial'])
                a=tape(y)
                assert a==(OUT/'worlds.i64').read_bytes()
                print('16-thread offline CPU rebuild',round(sec,3),'s, identical bytes',len(a),flush=True)
                j=engineering.measure(b['latency'],DNAS[0])
                print('full load p95',j[1]['p95_ns']/1000,'us',flush=True)
            rec=files.result()
            print('preflight, upstream, and training checked;',rec['scored'],'births,',
                  rec['common']['scalar_births'],'on the shared island',flush=True)
            from overview import verify as verify_diagram
            verify_diagram()
            from discrete_audit import run as verify_counts
            verify_counts()
            from reach import run as verify_reach
            verify_reach()
            from accounting import run as verify_accounting
            verify_accounting()
    print('PASS 8C', 'readonly' if readonly else 'pre-seal', 'full' if full else 'ledgers',
          f'{time.monotonic()-BEGIN:.3f}s',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--readonly',action='store_true')
    p.add_argument('--full',action='store_true')
    x=p.parse_args()
    main(x.full,x.readonly)

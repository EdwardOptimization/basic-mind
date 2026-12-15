"""Fully offline. Build only in a fresh temporary directory, then rederive the entire archive."""
import os,sys,time,json,tempfile,argparse,itertools
start=time.monotonic()
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
os.environ.update(OMP_WAIT_POLICY='PASSIVE',OMP_DYNAMIC='FALSE',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
from protocol import *
from pin import snapshot
from seal import verify
def check_receipts(x):
    load=lambda p:json.loads((OUT/p).read_text())
    marker=load('HOLDOUT_STARTED.json')
    assert marker['threads']==16 and marker['frozen']==sha(INDEX)
    runs=[load(n+'.json') for n in ('primary','replay1','replay2')]
    audit=load('replay_audit.json')
    assert audit['runs']==runs and audit['byte_differences']==[0,0]
    assert len(set(r['pid'] for r in runs))==3
    t=marker['time_ns'];assert t>x['time_ns'] and x['trials']==0 and x['genome_updates']==0
    for r in runs:
        assert t<=r['start_ns']<r['end_ns'] and r['exe']==x['binary']['examine']
        assert 'MuJoCo 4.0.0 16 threads' in r['stdout'] and runs[0]['records']==r['records']
        t=r['end_ns']
    for f,m in runs[0]['records'].items():
        assert sha(OUT/f)==m['sha256'] and (OUT/f).stat().st_size==m['bytes']
    checks=load('engineering.json')
    assert checks['latency']['p95_ns']<1500000 and checks['sanitizers']=='ASan+UBSan PASS'
    assert checks['ast']==ast_gate.audit()
    return runs[0]['records'],checks

def recompute(tmp):
    from scoring import exact,analyze
    from witnesses import audit
    from overview import draw
    from crosscheck import verify as check_dp
    import numpy as np
    from xml.etree import ElementTree as etree
    # Exhaustive check on small discrete sign-flip problems including ties.
    for n in range(8):
        d=np.array([(-1)**i*(i%4) for i in range(n)])
        assert exact(d)==sum(np.dot(d,a)>=d.sum() for a in itertools.product([-1,1],repeat=n))/2**n
    facts=analyze(tmp/'score')
    audit(tmp/'score')
    dump(tmp/'score/crosscheck.json',check_dp(tmp/'score'))
    draw(tmp/'score',tmp/'overview.svg')
    etree.parse(tmp/'overview.svg')
    assert sha(tmp/'overview.svg')==sha(OUT/'overview.svg')
    calc=lambda folder: {p.name:sha(p) for p in (folder/'score').iterdir()}
    assert calc(tmp)==calc(OUT)
    return facts
def check(require_seal=True):
    assert __debug__ and sys.flags.optimize==0
    with tempfile.TemporaryDirectory(prefix='v5_phase8d_') as temp,ThreadPoolExecutor(9) as ex:
        tmp=Path(temp)
        anchor=ex.submit(snapshot)
        manifests=ex.submit(verify) if require_seal else None
        jobs={k:ex.submit(build,k,tmp) for k in NAMES}
        frozen=authorized()
        assert frozen['flags']==FLAGS
        primary,checks=check_receipts(frozen)
        scores=ex.submit(recompute,tmp)
        for name,job in jobs.items():
            exe=job.result()
            assert sha(exe)==frozen['binary'][name],name
        now=bench(tmp)
        assert now['unit']==checks['unit'] and now['latency']['checksum']==checks['latency']['checksum']
        fresh=measure(tmp/'examine',tmp)
        assert fresh['records']==primary
        for k in primary:subprocess.run(['cmp',tmp/k,OUT/k],check=True)
        run([tmp/'switch',GENES[0],tmp/'balanced.csv'])
        assert sha(tmp/'balanced.csv')==frozen['switch']
        assert anchor.result()==json.loads((OUT/'upstream.before.json').read_text())
        assert (OUT/'upstream.before.json').read_bytes()==(OUT/'upstream.after.json').read_bytes()
        facts=scores.result()
        receipt=manifests.result() if manifests else 'development'
    elapsed=time.monotonic()-start
    assert elapsed<=25,elapsed
    print(json.dumps(dict(status='PASS',sealed_entries=receipt,seconds=round(elapsed,3),
        full_replay_s=fresh['seconds'],all_trial_rows=facts['new_rows'],MuJoCo_substeps=facts['mujoco_substeps'],
        byte_diff=0,aligned_scratch=facts['scratch_matched'],p95_us=now['latency']['p95_ns']/1000,
        tests=facts['tests'],holm_pass=facts['holm_pass'],criterion_7_2=facts['criterion_7_2'])))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for s in ('readonly','full'):p.add_argument('--'+s,action='store_true',required=True)
    p.parse_args()
    check()

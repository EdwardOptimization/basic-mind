"""Standalone, offline, read-only reconstruction. No CUDA, training simulation, or external domains."""
import sys,os,time
if not __debug__:raise SystemExit("python assertions are required")
sys.dont_write_bytecode=True
start=time.monotonic()
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp, tempfile,json
from benchmark import plans,trial,read,verify_frozen,receipt_check,SCORE
from pin import SRC,OUT,DOC,snapshot,sha
from seal import verify
from protocol import gate
from pedigree import validate
from design import unpack,packed
from stats import outputs
from anatomy import extra
import ast_gate,audit
import numpy as np
os.environ.setdefault("OMP_STACKSIZE","64M")

def run(args):
    return sp.check_output(args,cwd=SRC)
def upstream():
    s=snapshot()
    assert s==read(OUT/'upstream.before.json')==read(OUT/'upstream.after.json')
    return len(s['sha256'])
def histories(t):
    run(['g++','-std=c++17','-O3','-fopenmp','-march=native','history.cpp','-o',t/'history'])
    h,c=audit.audit(t)
    assert c==(OUT/'history.csv').read_text()
    assert h==read(OUT/'history_audit.json') and h['pass']
    return len(h['contrasts'])
def units(t):
    run(['bash','units.sh',t])
    for k in ['unit','history']:
        assert read(t/(k+'.json'))==read(OUT/'logs'/(k+'.json'))
    assert read(OUT/'logs/ast.json')==ast_gate.audit()
    return True
def ledger():
    v=validate()
    assert v['shared_islands']==v['cpu_islands']==0 and v['scored']==655360
    assert gate()==read(OUT/'fixtures.json')
    assert receipt_check()==read(OUT/'replay_audit.json')
    assert receipt_check()[0]['utc']>=read(OUT/'HOLDOUT_STARTED.json')['utc']
    return v['scored']
def microscopic(t):
    run(['g++','-O3','-fopenmp','-march=native','-mprefer-vector-width=512','-std=c++17','microscope.cpp','-o',t/'micro'])
    b=run([t/'micro',OUT/'DNA_Tidal.bin',OUT/'DNA_Mixed.bin'])
    assert b==(SCORE/'mechanism.csv').read_bytes()
    return b.decode()
def probe_rebuild(t):
    run(['g++','-O3','-fopenmp','-march=native','-mprefer-vector-width=512','-std=c++17','feasibility.cpp','-o',t/'feas'])
    x=run([t/'feas','384','1850000000'])
    assert x==(OUT/'feasibility.csv').read_bytes()
    return len(x.splitlines())-1
def blind(t):
    from design import verify as check_records, simulate
    run(['bash','evalbuild.sh',t])
    p=plans()
    b=(SCORE/'outcomes.bin').read_bytes()
    y=unpack(p,b)
    assert packed(y)==b
    receipt=read(SCORE/'primary.json')
    for name,v in check_records(p,y).items():assert v==receipt[name]
    # The entire independent binary streams are rechecked in ledger().
    # A stratified fresh numerical witness runs even in the fast offline mode.
    step=1 if '--replay-all' in sys.argv else 8
    q=({k:v[:,::step] for k,v in p[0].items()},p[1])
    fresh,_=simulate(t,q)
    for k,v in fresh.items():
        expected=y[k][:,::step] if k in p[0] else y[k]
        if k.startswith('Drift.'):
            # simulate generates a contiguous prefix; regenerate the whole panel.
            import ctypes as ct
            a=p[0]['Tidal.'+k.split('.')[1]][0]
            w=np.zeros_like(expected)
            ct.CDLL(str(t/'trial.so')).drifting(int(a[0]['seed']),len(a),int(a[0]['mode']),ct.c_void_p(w.ctypes.data))
            v=w
        assert expected.tobytes()==v.tobytes(),k
    print("Three complete ledgers incl. trajectories",receipt['rows'],"rows each. Fresh integration",sum(v.size for v in q[0].values()),"rows + full water & drift",flush=True)
    return p,y
def check(run_seal=True):
    if run_seal:count=verify()
    else:count='pre-seal'
    verify_frozen()
    with tempfile.TemporaryDirectory(prefix='verify-10c-') as tmp, ThreadPoolExecutor(8) as pool:
        d=Path(tmp)
        # Stress test the full fan in isolation before parallel replay.
        run(['g++','-std=c++17','-O3','-march=native','-mprefer-vector-width=512','latency.cpp','-o',d/'latency'])
        latency=json.loads(run([d/'latency']))
        assert latency['checksum']==read(OUT/'logs/latency.json')['checksum']
        assert latency['p95_ns']<1500000 and latency['edges']==16384
        print('1024-cell single-thread p95 (us)',latency['p95_ns']/1000,flush=True)
        jobs=[pool.submit(f,*args) for f,args in [(blind,[d]),(upstream,[]),(histories,[d]),(microscopic,[d]),(units,[d]),(ledger,[]),(probe_rebuild,[d])]]
        p,y=jobs[0].result()
        metrics={**outputs(p,y),**extra(y,jobs[3].result())}
        for k,s in metrics.items():assert (SCORE/k).read_bytes()==s.encode(),k
        assert jobs[4].result() and jobs[6].result()==6272
        print('upstream',jobs[1].result(),'history tests',jobs[2].result(),'unique scored births',jobs[5].result(),flush=True)
    g=read(SCORE/'graduation.json')
    assert g['science_conjunction_2d']==all(v['all'] for v in g['blocks'].values()) and not g['external_authorized']
    assert g['family']==148 and g['required']==46
    if run_seal:
        from overview import render
        assert (OUT/'overview.svg').read_text()==render()
    elapsed=time.monotonic()-start
    print(f"PASS files={count} Holm={g['holm_pass']}/{g['family']} required={g['required_pass']}/{g['required']} science_conjunction_2d={g['science_conjunction_2d']} seconds={elapsed:.3f}",flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in (['--readonly','--full'],['--readonly','--full','--replay-all'])
    check()

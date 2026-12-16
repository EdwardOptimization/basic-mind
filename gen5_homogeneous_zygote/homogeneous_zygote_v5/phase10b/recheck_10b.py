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
import ast_gate,audit,dissection,sensitivity
import numpy as np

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
    assert v['shared_islands']==v['cpu_islands']==0 and v['scored']==327680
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
    x=run([t/'feas','768','1910000000'])
    assert x==(OUT/'feasibility.csv').read_bytes()
    return len(x.splitlines())-1
def counterfactual(t):
    for k,v in {**dissection.dissect(t),**sensitivity.sensitivity(t)}.items():assert v==(SCORE/k).read_bytes()
    return True
def blind(t):
    run(['bash','evalbuild.sh',t])
    p,y,b,r=trial(t)
    assert b==(SCORE/'outcomes.bin').read_bytes()
    assert packed(unpack(p,b))==b
    q=read(SCORE/'primary.json')
    for k in r.keys()-{'pid','seconds','utc'}:assert q[k]==r[k]
    return p,y
def check(run_seal=True):
    if run_seal:count=verify()
    else:count='pre-seal'
    verify_frozen()
    with tempfile.TemporaryDirectory(prefix='verify-10b-') as tmp, ThreadPoolExecutor(8) as pool:
        d=Path(tmp)
        # Stress test the full fan in isolation before parallel replay.
        run(['g++','-std=c++17','-O3','-march=native','-mprefer-vector-width=512','latency.cpp','-o',d/'latency'])
        latency=json.loads(run([d/'latency']))
        assert latency['checksum']==read(OUT/'logs/latency.json')['checksum']
        assert latency['p95_ns']<1500000 and latency['edges']==16384
        print('1024-cell single-thread p95 (us)',latency['p95_ns']/1000,flush=True)
        jobs=[pool.submit(f,*args) for f,args in [(blind,[d]),(upstream,[]),(histories,[d]),(microscopic,[d]),(units,[d]),(ledger,[]),(probe_rebuild,[d]),(counterfactual,[d])]]
        p,y=jobs[0].result()
        metrics={**outputs(p,y),**extra(y,jobs[3].result())}
        for k,s in metrics.items():assert (SCORE/k).read_bytes()==s.encode(),k
        assert jobs[4].result() and jobs[6].result()==10880 and jobs[7].result()
        print('upstream',jobs[1].result(),'history tests',jobs[2].result(),'unique scored births',jobs[5].result(),flush=True)
    g=read(SCORE/'graduation.json')
    assert g['science_conjunction_2d']==all(v['all'] for v in g['blocks'].values())==g['external_authorized']
    assert g['family']==148 and g['required']==46
    if run_seal:
        from overview import render
        assert (OUT/'overview.svg').read_text()==render()
    elapsed=time.monotonic()-start
    print(f"PASS files={count} Holm={g['holm_pass']}/{g['family']} required={g['required_pass']}/{g['required']} science_conjunction_2d={g['science_conjunction_2d']} seconds={elapsed:.3f}",flush=True)
if __name__=='__main__':
    assert sys.argv[1:]==['--readonly','--full']
    check()

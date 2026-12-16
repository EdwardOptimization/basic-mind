"""Offline audit. --full checks every retained stream, every contrast and
every genealogy. --replay-all additionally re-integrates all test entries.
No remote access, CUDA, training simulation or external-domain imports.
"""
import sys,os,time
if not __debug__:raise SystemExit('Assertions must be enabled')
sys.dont_write_bytecode=True
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE',OMP_STACKSIZE='64M')
start=time.perf_counter()
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp, tempfile, json,numpy as np
from pin import SRC,OUT,DOC,snapshot,sha
from benchmark import plans,read,verify_frozen,receipt_check,SCORE
from seal import verify
from protocol import gate
from pedigree import validate
from design import unpack,packed,simulate
from recovery import records,check as check_recovery
from stats import outputs
from accounting import extra
import ast_gate
def run(args):
    return sp.check_output(args,cwd=SRC)
def upstream():
    s=snapshot()
    assert s==read(OUT/'upstream.before.json')==read(OUT/'upstream.after.json')
    return len(s['sha256'])
def engineering(t):
    run(['g++','-O3','-march=native','-std=c++17','unit.cpp','-o',t/'unit'])
    u=run([t/'unit'])
    assert u==(OUT/'logs/unit.json').read_bytes()
    for k in (0,1):
        run(['g++','-O3','-march=native','-std=c++17','-fopenmp',f'-DLEGACY={k}','transmission.cpp','-o',t/'trans'])
        assert run([t/'trans'])==(OUT/f'logs/transmit{k}.csv').read_bytes()
    run(['g++','-O3','-march=native','-std=c++17','-fopenmp','common_state.cpp','-o',t/'common'])
    assert run([t/'common'])==(OUT/'logs/common_state.csv').read_bytes()
    assert ast_gate.audit()==read(OUT/'logs/ast.json')
    return True
def history(t):
    run(['g++','-std=c++17','-O3','-fopenmp','-march=native','history.cpp','-o',t/'history'])
    assert run([t/'history'])==(OUT/'history.csv').read_bytes()
    return True
def ledger():
    assert gate()==read(OUT/'fixtures.json')
    info=validate()
    assert info['scored']==491520 and info['shards']==dict(local=list(range(1,6)),cloud=[6,7,8])
    assert info['selection_repeats']==info['cpu_islands']==info['shared_islands']==0
    assert read(OUT/'replay_audit.json')==receipt_check()
    return info['scored']
def blind(t):
    run(['bash','evalbuild.sh',t])
    p=plans()
    b=(SCORE/'outcomes.bin').read_bytes()
    y=unpack(p,b)
    assert packed(y)==b
    for receipt in receipt_check():
        for name,v in records(p,y).items():assert v==receipt[name]
    # Deterministic stratification including every panel, capacity, intervention
    # and lineage, in addition to checking all three full streams above.
    full='--replay-all' in sys.argv
    stride=1 if full else 32
    slots={k:(0 if full else j%stride) for j,k in enumerate(p[0])}
    q=({k:v[:,slots[k]::stride] for k,v in p[0].items()},
       [(name,dna,old,n if full or name=='Load' else 128) for name,dna,old,n in p[1]])
    fresh,_=simulate(t,q)
    for k,v in fresh.items():
        expected=y[k][:,slots[k]::stride] if k in p[0] else y[k][:,:v.shape[1]]
        assert expected.tobytes()==v.tobytes(),k
    fresh_worlds=sum(v.size for v in q[0].values())
    print('Full retained streams 3 x',receipt['rows'],'+ open water',receipt['water_rows'],'fresh integrations',fresh_worlds,'+',sum(4*v[3] for v in q[1]),flush=True)
    return p,y
def check(run_seal=True):
    count=verify() if run_seal else 'pre-seal'
    verify_frozen();check_recovery()
    with tempfile.TemporaryDirectory(prefix='verify-11a-') as tmp, ThreadPoolExecutor(6) as pool:
        d=Path(tmp)
        run(['g++','-std=c++17','-O3','-fno-math-errno','-march=native','latency.cpp','-o',d/'latency'])
        l=json.loads(run([d/'latency']))
        print('1024 cells full fan single-thread p95 us',l['p95_ns']/1000,flush=True)
        assert l['checksum']==read(OUT/'logs/latency.json')['checksum'] and l['edges']==16384 and l['p95_ns']<1500000,l
        jobs=[pool.submit(f,*args) for f,args in [(blind,[d]),(upstream,[]),(history,[d]),(engineering,[d]),(ledger,[])]]
        p,y=jobs[0].result()
        for k,s in {**outputs(p,y),**extra(y)}.items():assert (SCORE/k).read_bytes()==s.encode(),k
        assert jobs[2].result() and jobs[3].result()
        print('upstream entries',jobs[1].result(),'unique scored births',jobs[4].result(),flush=True)
    g=read(SCORE/'graduation.json')
    assert g['science_conjunction_2d']==all(v['all'] for v in g['blocks'].values()) and not g['external_authorized']
    if run_seal:
        from overview import render
        assert (OUT/'overview.svg').read_text()==render()
    elapsed=time.perf_counter()-start
    print(f"PASS files={count} Holm={g['holm_pass']}/{g['family']} required={g['required_pass']}/{g['required']} science_conjunction_2d={g['science_conjunction_2d']} seconds={elapsed:.3f}",flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in (['--readonly','--full'],['--readonly','--full','--replay-all'])
    check()

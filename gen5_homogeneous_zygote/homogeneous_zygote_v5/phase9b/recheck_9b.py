"""No network, new selection, or result writes. Rebuild under a temporary path."""
import os,sys,time
start=time.monotonic()
if not __debug__:raise SystemExit('assertions required')
sys.dont_write_bytecode=True
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE',MKL_NUM_THREADS='1')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp,tempfile,json
from pin import SRC,OUT,ROOT,snapshot
from seal import verify as manifest
from benchmark import plans,unpack,simulate,packed,verify,read,receipt_check,SCORE
from fixtures import gate
from stats import outputs
from analysis import summary
from engineering import scalar,bridge
from pedigree import validate

def upstream():
    a=read(OUT/'upstream.before.json')
    assert a==read(OUT/'upstream.after.json')==snapshot()
    return len(a['sha256'])
def lineage():
    validate()
    assert gate()==read(OUT/'fixtures.json')
    return 'ok'
def parity(tmp):
    exe=tmp/'parity'
    sp.run(['g++','-O2','-std=c++17','parity.cpp','-o',exe],cwd=SRC,check=True)
    assert json.loads(sp.check_output([exe]))==read(OUT/'development/parity.json')
def unit(tmp,i):
    exe=tmp/f'san{i}'
    sp.run(['g++','-std=c++17','-O1','-no-pie','-fsanitize=address,undefined','-fno-sanitize-recover=all',f'-DUNTIED={i}','unit.cpp','-o',exe],cwd=SRC,check=True)
    assert json.loads(sp.check_output([exe]))==read(OUT/f'development/san{i}.json')
def tables(p,b):
    rows=receipt_check()
    assert rows==read(OUT/'replay_audit.json')
    rec=read(OUT/'HOLDOUT_STARTED.json')
    assert rows[0]['utc']>=rec['utc']
    y=unpack(p,b)
    for k,v in verify(p,y).items():assert all(z[k]==v for z in rows)
    for k,v in {**outputs(p,y),**summary(y)}.items():
        assert (SCORE/k).read_bytes()==v.encode(),k
    g=read(SCORE/'graduation.json')
    assert not g['science_conjunction_2d'] and not g['external_authorized']
    return g['holm_pass'],g['family']
def check(tmp):
    build=sp.Popen(['bash','evalbuild.sh',tmp],cwd=SRC)
    with ThreadPoolExecutor(max_workers=8) as ex:
        f1=ex.submit(upstream);f2=ex.submit(lineage)
        f3=ex.submit(scalar,tmp);f4=ex.submit(parity,tmp)
        checks=[ex.submit(unit,tmp,i) for i in range(2)]
        p=plans();b=(SCORE/'outcomes.bin').read_bytes()
        t=ex.submit(tables,p,b)
        assert build.wait()==0
        y,dt=simulate(tmp,p)
        assert packed(y)==b
        assert dict(cpu=f3.result(),tied=bridge(tmp))==read(OUT/'development/bridge.json')
        f4.result()
        for x in checks:x.result()
        print('upstream',f1.result(),'lineage, units, sanitizers, AST and pool',f2.result(),'Holm',t.result(),flush=True)
        print('16 threads, %.3fs, %d replay bytes, delta 0, external closed'%(dt,len(b)))
if __name__=='__main__':
    if sorted(sys.argv[1:])!=['--full','--readonly']: raise SystemExit('require --readonly --full')
    print('manifest',manifest(),flush=True)
    from overview import render
    assert render().encode()==(OUT/'overview.svg').read_bytes()
    with tempfile.TemporaryDirectory() as d:check(Path(d))
    elapsed=time.monotonic()-start
    if elapsed>=30:raise SystemExit('verified, wall budget exceeded')
    print('PASS engineering verification, %.3fs, science_conjunction_2d=false'%elapsed)

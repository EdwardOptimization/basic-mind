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
from preflight import gate
from stats import outputs
from analysis import summary
from ledger import parts
from sensitivity import replay as sensitivity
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
    for k,v in {**outputs(p,y),**summary(y),**parts(y)}.items():
        assert (SCORE/k).read_bytes()==v.encode(),k
    g=read(SCORE/'graduation.json')
    assert g['science_conjunction_2d']==g['external_authorized']==all(x['all'] for x in g['blocks'].values())
    assert g['required']==sum(v['total'] for v in g['blocks'].values())
    assert g['required_pass']==sum(v['passed'] for v in g['blocks'].values())
    return g['holm_pass'],g['family']
def fixtures(tmp):
    # All organism scenarios. In addition to checking 100% of the archived scan
    # ledgers, re-simulate 16 addresses from each of its 212 strata per reef.
    from preflight import take,D
    import numpy as np
    for file in ('candidate','sanity'):
        sp.run(['g++','-std=c++17','-fopenmp','-O3','-march=native',file+'.cpp','-o',tmp/file],cwd=SRC,check=True)
    with np.load(D/'organism.npz',allow_pickle=False) as saved:
        specs=[('cut'+str(k),2014700000,1024,16,k,-1,0) for k in [0,1,2,4,7,8]]
        specs+=[('cap'+str(k),2014710000,32,k,0,-1,520) for k in (16,64,256,1024)]
        specs+=[('barren',2014720000,256,1024,0,0,0)]
        assert {v[0] for v in specs}==set(saved.files)
        for k,*args in specs:
            assert np.array_equal(take(tmp/'candidate',25,*args),saved[k])
    for w in [3,4]:
        check=take(tmp/'sanity',15,2011000000+w*100000,16,16,w)
        with np.load(D/f'scan{w}.npz',allow_pickle=False) as ref:
            assert np.array_equal(check,ref['a'].reshape(212,512,15)[:,:16].reshape(-1,15))
    return True
def build_latency(tmp):
    exe=tmp/'stress'
    sp.run(['g++','-std=c++17','-O3','-march=native','latency.cpp','-o',exe],cwd=SRC,check=True)
    return exe
def check(tmp):
    build=sp.Popen(['bash','evalbuild.sh',tmp],cwd=SRC)
    with ThreadPoolExecutor(max_workers=10) as ex:
        lat=ex.submit(build_latency,tmp)
        dev=ex.submit(fixtures,tmp)
        fx=ex.submit(sensitivity,tmp)
        f1=ex.submit(upstream);f2=ex.submit(lineage)
        f3=ex.submit(scalar,tmp);f4=ex.submit(parity,tmp)
        checks=[ex.submit(unit,tmp,i) for i in range(2)]
        p=plans();b=(SCORE/'outcomes.bin').read_bytes()
        t=ex.submit(tables,p,b)
        assert build.wait()==0
        y,dt=simulate(tmp,p)
        assert packed(y)==b
        assert dict(cpu=f3.result(),openwater=bridge(tmp))==read(OUT/'development/bridge.json')
        f4.result();assert dev.result()
        assert fx.result()==read(OUT/"development/sensitivity.json")
        for x in checks:x.result()
        print('upstream',f1.result(),'lineage, units, sanitizers, AST and pool',f2.result(),'Holm',t.result(),flush=True)
        print('16 threads, %.3fs, %d replay bytes, delta 0'%(dt,len(b)))
    stress=json.loads(sp.check_output([lat.result()]))
    initial=read(OUT/'development/latency.json')
    for field in ['cells','edges','samples','checksum']:assert initial[field]==stress[field]
    print('1024 cells, 16384 edges, current p95 %.3f ms'%(stress['p95_ns']/1e6),flush=True)
    assert stress['p95_ns']<1500000
if __name__=='__main__':
    if sorted(sys.argv[1:])!=['--full','--readonly']: raise SystemExit('require --readonly --full')
    print('manifest',manifest(),flush=True)
    from overview import render
    assert render().encode()==(OUT/'overview.svg').read_bytes()
    with tempfile.TemporaryDirectory() as d:check(Path(d))
    elapsed=time.monotonic()-start
    if elapsed>=30:raise SystemExit('verified, wall budget exceeded')
    g=read(SCORE/'graduation.json')
    print('PASS engineering verification, %.3fs, science_conjunction_2d=%s'%(elapsed,str(g['science_conjunction_2d']).lower()))

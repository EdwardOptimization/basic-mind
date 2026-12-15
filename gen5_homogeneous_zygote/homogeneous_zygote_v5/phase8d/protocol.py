"""One primary and two fresh-process verification runs. No environment warmup."""
from pin import SRC,ROOT,OUT,sha,dump
from build import LIB,FLAGS,build
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,os,sys,time,subprocess,tempfile
import ast_gate,tap
B=SRC.parent/'phase8b'
S=SRC.parent/'phase8c'
RB=OUT.parent/'phase8b'
RC=OUT.parent/'phase8c'
GENES=[RC/('DNA_'+name+'.bin') for name in ('B','A','Unicell')]
INDEX=OUT/'FROZEN.json'
MARK=OUT/'HOLDOUT_STARTED.json'
PINS={
    B/'plants.hpp':'92a4a6ee4c863d41fd8870ab5089f9f89564fc2f2dfc615f6609f2089e330ea9',
    B/'scratch.hpp':'410d432ad641e532a34c5ec7d08e3e9c1dd6f74c94fe822b78a61d00766d8e70',
    B/'kernel.hpp':'680f3b130b61445d6c0c5c68bd248a70a8b6ab7a4a1f217fd18f49bbdeba7f29',
    S/'kernel.hpp':'70fb1a7a1fabbc784750bc996b24f303a1d737587c77680118c6f4b49dc5b3da',
    S/'base.hpp':'a415c8e02b2eccae6ecd0a8fc72725df0fc922f28ca5b0d0272acd4be8a18bbc',
    S/'poisson.inc':'8105e5c8ce7f436840998b1f97fa620bed681008b98a8f173ba806c009303143',
    GENES[0]:'905deb2d05008518c475f3aadb17f5a4029b8b78faf4f128f6fecdd7ac026b87',
    GENES[1]:'695ce217ea353a412722a46ee988659d7579b20b3522ad5463791894d3c70a13',
    GENES[2]:'912660d1349b759963bacad0668146e0bba1a4f2ebdacc210fb7bab3c55e730d',
    RB/'assay/panel.bin':'1dd886015c91cbdf961fa704a8e9d935bcc2a08367b09eafd6a962ee7763b7fe',
    RB/'score/outcomes.csv':'125e80dab04e528e7188b059c3261bce4343ea8770d96fe292e7855515b9c6f0'}
NAMES=('unit','latency','switch','examine')
def anchors():
    tap.check()
    assert all(p.stat().st_size==80 for p in GENES)
    for p,h in PINS.items():assert sha(p)==h,p
    names='pin.py protocol.py tap.py ast_gate.py build.py'.split()
    paths=[*PINS,*SRC.glob('*.cpp'),*SRC.glob('*.hpp'),*(SRC/n for n in names),OUT/'EVAL_PLAN.md',OUT/'upstream.before.json']
    return {**{str(p.relative_to(ROOT)):sha(p) for p in paths},LIB.name:sha(LIB)}
def run(cmd):
    return subprocess.check_output(cmd,text=True)
def bench(tmp):
    tests=json.loads(run([tmp/'unit',*GENES]))
    assert tests['native_tick_diff']==tests['isolate_diff']==0 and tests['signed_maps']==24
    a=list(map(int,run([tmp/'latency',GENES[0]]).split()))
    assert a[0]==2048 and a[1]>0 and a[3]<1500000
    return dict(unit=tests,latency=dict(zip('samples nonzero p50_ns p95_ns p99_ns checksum'.split(),a)))
def prereg(tmp):
    assert not MARK.exists() and not INDEX.exists()
    data=anchors()
    with ThreadPoolExecutor(5) as ex:
        jobs=[ex.submit(build,n,tmp) for n in NAMES]
        ast=ast_gate.audit()
        for f in jobs:f.result()
    setup=bench(tmp)
    san=tmp/'san';san.mkdir(exist_ok=True)
    build('unit',san,True)
    assert json.loads(run([san/'unit',*GENES]))==setup['unit']
    setup.update(sanitizers='ASan+UBSan PASS',ast=ast)
    run([tmp/'switch',GENES[0],OUT/'balanced.csv'])
    dump(OUT/'engineering.json',setup,True)
    dump(INDEX,dict(time_ns=time.time_ns(),pinned=data,binary={n:sha(tmp/n) for n in NAMES},
        gcc=run(['g++','--version']).splitlines()[0],flags=FLAGS,account='3N+ceil(E/4)+320D+5J; AWAKE=131072; BIRTH=41000',
        pins='signed Q10, full-wave pedestal 1/4, equal-angle Q14, readout 1024/416',
        switch=sha(OUT/'balanced.csv'),tests=sha(OUT/'engineering.json'),trials=0,genome_updates=0),True)
    print('preflight',setup['unit'],setup['latency'],flush=True)
def authorized():
    x=json.loads(INDEX.read_text());assert anchors()==x['pinned']
    assert sha(OUT/'balanced.csv')==x['switch'] and sha(OUT/'engineering.json')==x['tests']
    return x
def measure(exe,folder,stride=1):
    panel=folder/'panel.bin'; steps=folder/'telemetry.bin'
    assert not panel.exists() and not steps.exists()
    start=time.time_ns()
    p=subprocess.Popen([exe,*GENES,panel,steps,str(stride)],stdout=subprocess.PIPE,text=True)
    log=p.communicate()[0];end=time.time_ns()
    assert p.returncode==0 and 'MuJoCo 4.0.0 16 threads' in log
    return dict(pid=p.pid,start_ns=start,end_ns=end,seconds=(end-start)/1e9,stdout=log,
        exe=sha(exe),records={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in (panel,steps)})
def launch(tmp):
    x=authorized()
    assert sha(tmp/'examine')==x['binary']['examine']
    dump(MARK,dict(frozen=sha(INDEX),time_ns=time.time_ns(),threads=16),True)
    result=[]
    for i in range(3):
        with tempfile.TemporaryDirectory() as scratch:
            folder=OUT if not i else Path(scratch)
            evidence=measure(tmp/'examine',folder)
            if i:
                for k in evidence['records']:
                    subprocess.run(['cmp',OUT/k,folder/k],check=True)
                assert evidence['records']==result[0]['records']
            result.append(evidence)
            dump(OUT/('primary.json' if not i else f'replay{i}.json'),evidence,True)
            print(i,evidence,flush=True)
    assert len(set(a['pid'] for a in result))==3
    dump(OUT/'replay_audit.json',dict(runs=result,byte_differences=[0,0],scope='all trial floats, substep SHA-256, final pools, shadow digests and B256 steps'),True)
if __name__=='__main__':
    folder=Path(sys.argv[2])
    {'prepare':prereg,'launch':launch}[sys.argv[1]](folder)

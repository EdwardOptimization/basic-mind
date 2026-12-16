"""Exclusive first evaluation, followed by independent read-only replays."""
import os,sys,time,hashlib,platform,subprocess,tempfile
from protocol import *
from design import *
from stats import outputs
from pathlib import Path

def independent(lib):
    dnas=authorized()
    tasks=bins(dnas,BASE)
    y,sec=simulate(lib,tasks,16)
    return dnas,tasks,y,sec

def electrical(exe):
    with tempfile.TemporaryDirectory(prefix='tide9a-pulses-') as tmp:
        dest=Path(tmp)/'table'
        subprocess.run([exe,OUT/'DNA_B.bin',dest],check=True)
        return dest.read_bytes()

def run(tag,lib,exe):
    assert tag in ('primary','replay1','replay2')
    if tag=='primary':
        champs()
        dump(OUT/'HOLDOUT_STARTED.json',dict(utc=time.time(),freeze=sha(OUT/'FROZEN.json'),
                 champions=sha(OUT/'CHAMPIONS.json')),True)
    elif tag=='replay1':assert (OUT/'primary.json').exists()
    else:assert (OUT/'replay1.json').exists()
    assert not (OUT/(tag+'.json')).exists()
    then=time.monotonic()
    dnas,plans,y,dt=independent(lib)
    raw=tape(y)
    sw=electrical(exe)
    info=audit(y,plans)
    target=OUT/'worlds.i64'
    if tag=='primary':
        with target.open('xb') as f:f.write(raw)
        with (OUT/'switch.csv').open('xb') as f:f.write(sw)
    else:
        assert raw==target.read_bytes() and sw==(OUT/'switch.csv').read_bytes()
    rec=dict(tag=tag,utc=time.time(),pid=os.getpid(),threads=16,platform=platform.machine(),
             engine_seconds=dt,elapsed=time.monotonic()-then,sha256=hashlib.sha256(raw).hexdigest(),
             bytes=len(raw),different_bytes=0,library=sha(lib),witness=sha(exe),
             electrical_sha=hashlib.sha256(sw).hexdigest(),electrical_bytes=len(sw),**info)
    dump(OUT/(tag+'.json'),rec,True)
    print(rec,flush=True)

def score():
    dnas=authorized()
    plans=bins(dnas,BASE);y=load((OUT/'worlds.i64').read_bytes(),plans)
    checks=[read_json(OUT/(k+'.json')) for k in ('primary','replay1','replay2')]
    assert len(set(c['sha256'] for c in checks))==1 and len(set(c['pid'] for c in checks))==3
    scores=OUT/'score';scores.mkdir()
    for name,data in outputs(dnas,plans,y,(OUT/'switch.csv').read_bytes()).items():
        (scores/name).write_text(data)
    print((scores/'graduation.json').read_text())
if __name__=='__main__':
    if sys.argv[1]=='score':score()
    else:run(sys.argv[1],Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())

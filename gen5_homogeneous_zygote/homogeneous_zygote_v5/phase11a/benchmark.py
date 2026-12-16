"""Exclusive holdout process and two deterministic replays. No selection."""
import os,time,sys,subprocess,json,hashlib,zlib
from pathlib import Path
from pin import SRC,OUT,dump,sha
from protocol import check
from pedigree import validate,read,DNAS
from design import layout,simulate,packed,unpack,verify
from stats import outputs
import numpy as np
SCORE=OUT/'score'
BASE=1650000000
def bundle():
    return dict(origin=sha(OUT/'PRIMARY_STARTED.json'),ancestry=sha(OUT/'selection/verification.json'),
       dnas={f:sha(OUT/f) for f in DNAS},analysis={f:sha(SRC/f) for f in ['design.py','pedigree.py','stats.py','benchmark.py','trial.cpp','openwater.cpp','evalbuild.sh','history.cpp']},
       plan=sha(OUT/'EVAL_PLAN.md'),supplement=sha(OUT/'SCORING.md'),base=BASE,threads=16,genome_updates=0,history=sha(OUT/'history.csv'))
def verify_frozen():
    check()
    assert bundle()==read(OUT/'FROZEN.json')['manifest']
    q=read(OUT/'HOLDOUT_STARTED.json')
    assert q['freeze']==sha(OUT/'FROZEN.json')
    assert q['utc']>=read(OUT/'FROZEN.json')['utc']>=read(OUT/'PRIMARY_STARTED.json')['start']
def plans():
    verify_frozen()
    return layout([np.fromfile(OUT/f,'u1') for f in DNAS],BASE)
def trial(tmp):
    p=plans()
    y,t=simulate(tmp,p)
    receipt=dict(seconds=t,threads=16,pid=os.getpid(),utc=time.time(),**verify(p,y))
    b=packed(y);receipt.update(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
    print(receipt,flush=True)
    return p,y,b,receipt
def receipt_check():
    path=SCORE/'outcomes.bin'
    rows=[read(SCORE/(k+'.json')) for k in ('primary','replay_a','replay_b')]
    assert len({r['pid'] for r in rows})==3
    assert all(r['sha256']==sha(path) and r['threads']==16 for r in rows)
    assert all(r['delta_bytes']==0 and r['bytes']==path.stat().st_size for r in rows[1:])
    original=path.read_bytes()
    for k in ('replay_a','replay_b'):
        # Keep independent reconstruction streams, not only digest receipts.
        assert zlib.decompress((SCORE/(k+'.bin.z')).read_bytes())==original
    assert rows[0]['utc']<rows[1]['utc']<rows[2]['utc']
    return rows
def main(tmp,which):
    if which=='open':
        check();validate()
        assert not (OUT/'HOLDOUT_STARTED.json').exists()
        dump(OUT/'FROZEN.json',dict(utc=time.time(),manifest=bundle()),True)
        dump(OUT/'HOLDOUT_STARTED.json',dict(utc=time.time(),freeze=sha(OUT/'FROZEN.json')),True)
        SCORE.mkdir(exist_ok=True)
        assert not any(SCORE.iterdir())
        p,y,b,r=trial(tmp)
        with (SCORE/'outcomes.bin').open('xb') as f:f.write(b)
        dump(SCORE/'primary.json',r,True)
        # All scientific outcomes are computed from the original single run.
        for name,s in outputs(p,y).items():
            with (SCORE/name).open('x') as f:f.write(s)
        for k in ['replay_a','replay_b']:
            subprocess.run([sys.executable,'-B',SRC/'benchmark.py',tmp,k],check=True)
        dump(OUT/'replay_audit.json',receipt_check(),True)
    elif which in ('replay_a','replay_b'):
        assert not (SCORE/(which+'.json')).exists()
        p,y,b,r=trial(tmp)
        assert b==(SCORE/'outcomes.bin').read_bytes()
        with (SCORE/(which+'.bin.z')).open('xb') as out:out.write(zlib.compress(b,2))
        dump(SCORE/(which+'.json'),dict(**r,delta_bytes=0),True)
    else:raise ValueError()
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])

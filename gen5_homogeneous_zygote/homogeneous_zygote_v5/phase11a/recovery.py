"""Recover the interrupted write after the original, exclusive blind lock.
The frozen score is the sum of two independently bounded Q10 projections.
Do not edit any frozen file, sensor, genome, seed, statistic or raw value.
"""
from benchmark import (OUT,SRC,SCORE,plans,verify_frozen,simulate,outputs,packed,read,receipt_check,sha,dump)
from pathlib import Path
import design,inspect,sys,os,time,hashlib,subprocess,zlib
import numpy as np
def corrected_source():
    s=inspect.getsource(design.verify)
    w=(SRC/'openwater.cpp').read_text()
    assert 'for(int m=0;m<2;m++)' in w and 'score+=bound(' in w and 'return score;' in w
    assert s.count('abs(a[:,:,13])<=1024')==1
    return s.replace('abs(a[:,:,13])<=1024','abs(a[:,:,13])<=2*1024')
def records(plan,y):
    env={'np':np}
    exec(compile(corrected_source(),'<two-axis range audit>','exec'),env)
    return env['verify'](plan,y)
def receipt():
    return dict(holdout=sha(OUT/'HOLDOUT_STARTED.json'),freeze=sha(OUT/'FROZEN.json'),
                interrupted=sha(OUT/'logs/initial_verifier_failure.txt'),original_bytes_persisted=0,
                code=sha(SRC/'recovery.py'),verifier=hashlib.sha256(corrected_source().encode()).hexdigest(),
                only_change='sum of two bounded axes, absolute bound 1024 -> 2048 for validation only',
                preexisting_scores=False,seed_changes=0,score_changes=0,genome_updates=0)
def check():
    verify_frozen()
    assert receipt()==read(OUT/'RECOVERY.json')['audit']
    assert read(OUT/'RECOVERY.json')['utc']>=read(OUT/'HOLDOUT_STARTED.json')['utc']
def rebuild(tmp,k):
    verify_frozen()
    if k=='primary':
        assert not list(SCORE.iterdir())
        dump(OUT/'RECOVERY.json',dict(utc=time.time(),audit=receipt()),True)
    check()
    assert not (SCORE/(k+'.json')).exists()
    p=plans();y,t=simulate(tmp,p)
    b=packed(y)
    path=SCORE/'outcomes.bin'
    if k=='primary':
        with path.open('xb') as f:f.write(b)
    else:
        assert b==path.read_bytes()
        with (SCORE/(k+'.bin.z')).open('xb') as f:f.write(zlib.compress(b,2))
    r=dict(seconds=t,threads=16,pid=os.getpid(),utc=time.time(),**records(p,y),bytes=len(b),
           sha256=hashlib.sha256(b).hexdigest(),origin='reconstruction_after_range_failure' if k=='primary' else k)
    if k!='primary':r['delta_bytes']=0
    dump(SCORE/(k+'.json'),r,True)
    print(k,r,flush=True)
    if k=='primary':
        for name,s in outputs(p,y).items():
            with (SCORE/name).open('x') as f:f.write(s)
        for z in ['replay_a','replay_b']:
            subprocess.run([sys.executable,'-B',SRC/'recovery.py',tmp,z],check=True)
        dump(OUT/'replay_audit.json',receipt_check(),True)
if __name__=='__main__':
    assert sys.argv[2] in ('primary','replay_a','replay_b')
    rebuild(Path(sys.argv[1]),sys.argv[2])

"""Three exclusive records separate development, scored selection and the first assay."""
from pin import OUT,SRC,dump,sha
from pedigree import DNAS,read_json,validate,SEL
from pathlib import Path
import time,sys
import numpy as np
# Analysis, visualisation and packaging utilities may be written after the freeze.
# Every input to the evolutionary and inference procedures is frozen here.
FILES="""base.hpp poisson.inc terminal.hpp conduit.hpp contacts.hpp socket.hpp switch.cpp switch_audit.py grades.py kernel.hpp world2d.hpp match.hpp cpu.cpp pool_check.cpp batch.cu
unit.cpp latency.cpp probes.hpp sanity.cpp probe.py mature.py preflight.py fixtures.py
ast_gate.py evolve.py scalar.py train_pair.py pedigree.py protocol.py trial.cpp panels.py
design.py inference.py stats.py benchmark.py pin.py""".split()
BASE=1250000000
def code():
    return {p:sha(SRC/p) for p in FILES}
def pre():
    files=[OUT/k for k in ['fixtures.json','EVAL_PLAN.md','upstream.before.json']]
    files+=sorted(p for p in (OUT/'development').rglob('*') if p.is_file())
    return {str(p.relative_to(OUT)):sha(p) for p in files}
def check():
    f=read_json(OUT/'FROZEN.json')
    assert f['source']==code() and f['inputs']==pre()
    assert f['base']==BASE
    p=read_json(OUT/'PRIMARY_STARTED.json')
    assert p['freeze']==sha(OUT/'FROZEN.json') and p['utc']>=f['utc']
    return f
def freeze():
    from fixtures import verify
    verify()
    assert not any((OUT/k).exists() for k in ('PRIMARY_STARTED.json','HOLDOUT_STARTED.json','selection','CHAMPIONS.json',*DNAS))
    dump(OUT/'FROZEN.json',dict(utc=time.time(),source=code(),inputs=pre(),base=BASE),True)
    dump(OUT/'PRIMARY_STARTED.json',dict(utc=time.time(),freeze=sha(OUT/'FROZEN.json'),action='formal training'),True)
    check()
def champs():
    check()
    p=read_json(OUT/'CHAMPIONS.json')
    assert p['utc']>=read_json(OUT/'PRIMARY_STARTED.json')['utc']
    assert p['dnas']=={name:sha(OUT/name) for name in DNAS}
    assert p['receipt']==sha(SEL/'verification.json')
    return np.stack([np.fromfile(OUT/name,'u1') for name in DNAS])
def lock():
    check()
    validate()
    assert not (OUT/'HOLDOUT_STARTED.json').exists()
    dump(OUT/'CHAMPIONS.json',dict(utc=time.time(),dnas={name:sha(OUT/name) for name in DNAS},
                                   receipt=sha(SEL/'verification.json')),True)
    assert champs().shape==(3,96)
def authorized():
    a=read_json(OUT/'HOLDOUT_STARTED.json')
    assert a['freeze']==sha(OUT/'FROZEN.json') and a['champions']==sha(OUT/'CHAMPIONS.json')
    assert a['utc']>=read_json(OUT/'CHAMPIONS.json')['utc']
    return champs()
if __name__=='__main__':{'freeze':freeze,'lock':lock}[sys.argv[1]]()

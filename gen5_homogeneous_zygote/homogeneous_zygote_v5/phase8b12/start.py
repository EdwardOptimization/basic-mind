"""Lock the tournament before either device starts. Holdout has its own second lock."""
from pin import *
from fixtures import check
from train_pair import FILES
from ast_gate import audit
import time
def stamp():
    p=[OUT/k for k in ('EVAL_PLAN.md','SELECTION.md','fixtures.json','development.npz','development_tests.json','upstream.before.json')]+[SRC/k for k in FILES+['start.py','mature.py','protocol.py','trial.cpp','stats.py','graduation.py','fixtures.py','gate.py','unit.cpp','sanity.cpp','probes.hpp','baseline.hpp','seal.py']]
    return {str(k.relative_to(ROOT)):sha(k) for k in p}
if __name__=='__main__':
    f=check()
    assert f['passed'] and f['micro']['pass'] and sum(f['gen0']['positive'])>=32
    audit()
    d=stamp()
    for k in d:(ROOT/k).chmod(0o444)
    dump(OUT/'PRIMARY_STARTED.json',dict(utc=time.time(),files=d),True)
    (OUT/'PRIMARY_STARTED.json').chmod(0o444)

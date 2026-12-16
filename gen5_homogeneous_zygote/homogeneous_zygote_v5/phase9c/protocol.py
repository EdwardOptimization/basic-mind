"""Start only once. Scoring and holdout addresses freeze separately before opening."""
from pin import SRC,OUT,dump,sha
from remote import FILES
import json,time
def inputs():
    names=FILES+['pin.py','design.py','pedigree.py','parallel.sh','candidate.cpp','sanity.cpp','probes.hpp','unit.cpp','units.sh','latency.cpp','preflight.py','ast_gate.py','panels.py','trial.cpp','inference.py','remote.py','protocol.py','evalbuild.sh']
    return dict(code={name:sha(SRC/name) for name in names},evidence={name:sha(OUT/name) for name in ['upstream.before.json','EVAL_PLAN.md','fixtures.json','logs/sm120.log','logs/sm80.log','logs/remote.json']})
def check():
    rec=json.loads((OUT/'PRIMARY_STARTED.json').read_text())
    assert rec['inputs']==inputs()
if __name__=='__main__':
    from preflight import gate
    assert gate()==json.loads((OUT/'fixtures.json').read_text())
    dump(OUT/'PRIMARY_STARTED.json',dict(start=time.time(),inputs=inputs(),assay='selection only'),True)
    check()

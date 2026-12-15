"""One-way lock, on disk before the first held-out world is generated."""
from pin import SRC, OUT, ROOT, sha, dump
from protocol import manifest
from fixtures import check
from ast_gate import audit
from pedigree import read_files,ancestry
import json,time
LOCKED=("exposures.py balance.py start.py mature.py contact_audit.py gate.py base.hpp probes.hpp baseline.hpp world2d.hpp kernel.hpp match.hpp sanity.cpp fixtures.py unit.cpp cpu.cpp batch.cu "
        "probe.py evolve.py pedigree.py train_pair.py protocol.py trial.cpp stats.py graduation.py seal.py ast_gate.py pin.py latency.cpp").split()
EVIDENCE=['development_tests.json','selection_slices.npz','PRIMARY_STARTED.json','development.npz','CONTACT.md','EVAL_PLAN.md','SELECTION.md','DIAGNOSTICS.md','upstream.before.json','fixtures.json','sanity_1.npy','logs/unit_pre.log','logs/gen0.log','physics.json',
          'selection/INPUTS.json','selection/GENOMES.json','selection/CANARY.json','selection/TIMING.json',
          'selection/DNA_B.bin','selection/DNA_Unicell.bin']
def gather():
    paths=[SRC/p for p in LOCKED]+[OUT/p for p in EVIDENCE]
    for gpu in ('cloud','local'):
        paths+=sorted((OUT/'selection'/gpu).glob('*'))

    return paths
def lock():
    assert not (OUT/"FROZEN.json").exists() and not (OUT/"HOLDOUT_STARTED.json").exists()
    check();audit();ancestry(read_files()[0])
    paths=gather()
    for f in paths:f.chmod(0o444)
    d={str(f.relative_to(ROOT)):sha(f) for f in paths}
    dump(OUT/'FROZEN.json',dict(utc=time.time(),sha256=d,design=manifest()),True)
    (OUT/'FROZEN.json').chmod(0o444)
    print("frozen",len(paths),sha(OUT/"FROZEN.json"))
def verify_lock():
    f=json.loads((OUT/'FROZEN.json').read_text())
    assert f["design"]==manifest()
    assert {str(p.relative_to(ROOT)):sha(p) for p in gather()}==f["sha256"]
    assert all(not (p.stat().st_mode & 0o222) for p in gather())
    return f
if __name__=='__main__':lock();verify_lock()

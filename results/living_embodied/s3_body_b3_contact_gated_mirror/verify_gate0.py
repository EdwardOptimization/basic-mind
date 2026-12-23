"""Audit the failed Gate 0 only. Does not grant training permission."""
import os,sys,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
if not __debug__:raise RuntimeError('assertions required')
if not os.environ.get('B3_REPLAY'):
    os.execvp('bash',['bash','-ec','mkdir -p .cache; source env.sh; export B3_REPLAY=1; exec "$P" -B verify_gate0.py'])
def run(*args):
    subprocess.run(args,check=True)
run('sha256sum','--quiet','-c','initial.sha256')
run('bash','build.sh')
run('bash','build.sh','gpu')
from evidence import collect,gate
import json,native_gate,fixtures,population_check,gpu_gate
assert not list(Path('raw').glob('g*.npz'))
assert not any(Path(f).exists() for f in ('LOCK.md','champion.sha256','results/gate.json','release.sha256'))
fixtures.make(True)
assert gpu_gate.fixtures()==json.loads(Path('results/parity.json').read_text())
native_gate.run(True)
population_check.run(True)
run(sys.executable,'-B','independent.py')
d=collect()
assert d==json.loads(Path('results/gate_failed.json').read_text())
assert d['failed']==['RoundedCube20 fwd_r']
try:gate()
except AssertionError:pass
else:raise RuntimeError('gate adjudication drift')
print('GATE 0 EVIDENCE REPLAY PASS | SCIENTIFIC GATE FAIL | TRAINING BLOCKED')

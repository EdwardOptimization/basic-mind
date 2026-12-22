import runtime
import verify,ast,json,csv
from pathlib import Path
import numpy as np
from pipeline import check,dump
check('initial','native')
assert verify.pre.check()==verify.pre.read('gate0')
s=json.loads(Path('results/timing.json').read_text())
g=len(s['gens'])
verify.replay_pgpe(g)
trace=Path('train.log').read_text().split(f'generation {g} ')[-1]
rows=[ast.literal_eval(line) for line in trace.splitlines() if line.startswith("{'n':")]
assert rows[-1]['peaks'][2]!=0 and not Path(f'raw/g{g+1:02}.npz').exists()
scores=np.array([float(r['score']) for r in csv.DictReader(open('results/evolution.csv'))]).reshape(-1,4,2)
d=dict(status='BLOCKED_OVERFLOW',gate0=True,accepted_generations=g,replayed_pgpe=g,accepted_lives=g*16384,attempted_lives=(g+1)*16384,failed_generation=g+1,completed_batches_printed_before_assertion=rows,fitness_by_arm=scores.mean(-1).tolist(),completed_peaks=np.max([t['peaks'] for b in s['gens'] for t in b['batch']],axis=0).tolist(),champions=False,unsealed=False)
dump('results/attempt_audit.json',d)
print(d)

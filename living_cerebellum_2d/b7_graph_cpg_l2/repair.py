"""Replay JointLock only with a retained CUDA graph input. No changes to locked code or randomness."""
from run_b7 import *
import run_b7 as run
from retained import Env
f=json.load(open('frozen.json'))
assert all(sha(p)==h for p,h in f['sha'].items())
assert Path('retained.py').read_text().replace('        self.mask_storage = self.it.gi_frame.f_locals["mask"]\n','')==Path('engine.py').read_text()
assert all(sha(p)==h for p,h in json.load(open('amendment.json')).items())
run.Env=Env
with t.cuda.stream(t.cuda.Stream()):
    for seed in range(31,36):
        for label in labels[-2:]:
            gc.collect();t.cuda.empty_cache()
            assert not Path(f'raw/{seed}_{label}.npz').exists()
            run.run(seed,label,f['cfg'])

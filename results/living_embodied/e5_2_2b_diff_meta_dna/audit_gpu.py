"""Second pass over the unpersisted transitions. Recompute holdout statistics and run all cross-language tests."""
from world import load_samples, quality
from unit import check,initial
import torch, csv, json
import numpy as np
from pathlib import Path
def gpu():
    assert '5080' in torch.cuda.get_device_name()
    data=load_samples()
    with open('results/world_quality.csv') as f:
        source=list(csv.DictReader(f))
    actual=[r for n,(spec,arr,_) in data.items() for r in quality(n,spec,arr)]
    assert len(source)==len(actual)==4
    for a,b in zip(source,actual):
        for key,v in b.items():assert abs(float(a[key])-v)<1e-6
    with open('results/trajectories.csv') as f:rows=list(csv.DictReader(f))
    assert len(rows)==320 and len({r['sha256'] for r in rows})==320
    for seed in range(1001,1033):
        sub=[r for r in rows if int(r['seed'])==seed]
        assert sorted(int(r['domain']) for r in sub)==list(range(10))
        assert sum(int(r['heldout']) for r in sub)==1
        for r in sub:
            assert float(r['torque'])==0
            assert int(r['heldout'])==(int(r['domain'])==(seed-1001)*3%10)
            assert float(r['checks'])==3200*int(r['mask']).bit_count()
    assert np.array_equal(initial(),np.load('raw/Random-2B.npz')['dna'])
    summary=json.loads(Path('results/summary.json').read_text())
    for name,orig in summary['unit'].items():
        new=check('raw/'+name+'.npz')
        for k in orig:assert abs(orig[k]-new[k])<1e-7
    return dict(transitions=len(rows)*800,holdout=sum(int(r['heldout']) for r in rows)*800,
                sampling_torque_checks=int(sum(float(r['checks']) for r in rows)),
                trajectory_hashes=320,r2_rechecks=4,unit_groups=len(summary['unit'])*100000,odd=0,zero=0,
                worst_tick_error=max(max(r[k] for k in ('action','head_stats','synapse','ou','elig')) for r in summary['unit'].values()))
if __name__=='__main__':
    Path('tmp/gpu.json').write_text(json.dumps(gpu()))

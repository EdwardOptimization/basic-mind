from pathlib import Path
import hashlib,json,sys,os
import numpy as np
import torch as t
from train_base import Birth,gate
from living_mind import SHA,P
from quad_env import Quad,mj
from run_l1 import digest,locked,ARMS
def check_birth():
    assert mj.mj_versionString()=='4.0.0'
    assert digest(P)==SHA
    b=Birth().eval()
    b.load_state_dict(t.load('raw/innate_base.pt',map_location='cpu',weights_only=True))
    rival=t.load('raw/static_rma.pt',map_location='cpu',weights_only=True)
    assert all(t.equal(b.state_dict()[k],v) for k,v in rival.items())
    assert all(t.isfinite(v).all() for v in b.state_dict().values())
    ref=json.loads(Path('results/base_gate.json').read_text())
    result=gate(b,ref['step'])
    for key,row in result['rows'].items():np.testing.assert_allclose(row,ref['rows'][key],atol=1e-8,rtol=0)
    assert ref['passed']==result['passed']
    return result
def replay(seed,data):
    e=Quad(seed);e.reset()
    assert e.d.ncon==0
    for k,(u,f) in enumerate(zip(data['actions'],data['forces'])):
        np.testing.assert_array_equal(e.goal,data['goals'][k])
        x,v,c=e.step(u,3000<=k<12000,f,True)
        np.testing.assert_array_equal(e.d.qpos,data['poses'][k])
        np.testing.assert_allclose([v*1000,c,x[24],e.pen*1000],data['rows'][k,:4],atol=1e-10)
def main():
    result=check_birth()
    audit=dict(dna=SHA,gate_reproduced=True,passed=result['passed'],formal_files=len(list(Path('raw').glob('*.npz'))),innate=digest('raw/innate_base.pt'),static=digest('raw/static_rma.pt'))
    if not result['passed']:
        audit['status']='BLOCKED_BASE_GATE'
        Path('results/audit.json').write_text(json.dumps(audit,indent=2))
        print(audit)
        return 2
    cfg=locked()
    for arm in ARMS:
        for seed in cfg['formal']:
            with np.load(f'raw/{seed}_{arm}.npz') as data:
                assert all(np.isfinite(data[k]).all() for k in data.files)
                r=data['rows']
                assert len(r)==13500 and r[:,3].max()<26 and np.quantile(r[:,4],.99)<1
                assert not np.any(r[:,6]*(1-r[:,9]))
                replay(seed,data)
    for line in Path('checksums.sha256').read_text().splitlines():
        h,path=line.split('  ',1)
        assert digest(path)==h
    return 0
if __name__=='__main__':sys.exit(main())

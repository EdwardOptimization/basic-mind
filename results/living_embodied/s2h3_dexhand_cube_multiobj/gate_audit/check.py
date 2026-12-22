"""Runs from project result directory, checks all gate evidence and champion identity."""
import json,numpy as np
from pathlib import Path
def evidence():
    a=np.load('raw/champions.npz')['dna']
    from pgpe import expand
    out={}
    for tag,fixture in [('champion_math','champion_math'),('gate0_champs','math'),('fp64_champs','champion_math'),('fp64_initial_input','math')]:
        r=json.loads(Path('results/'+tag+'.json').read_text())
        assert len(r)==12
        with np.load('raw/'+tag+'.npz') as data,np.load('raw/'+fixture+'.npz') as inputs:
            assert np.array_equal(data['dna'],expand(a))
            for i,x in enumerate(r):
                n=str(x['n'])
                assert np.array_equal(data['x'+n],inputs['x'+n])
                err=np.max(np.abs(data['gpu'+n][i%4]-data['cpu'+n][i%4,:,:int(n)]))
                assert err==x['max_action'] and x['perm']==x['gpu_perm']==x['v_all_state']==0 and x['scale']<.01 and x['spread']<1e-10
        out[tag]=max(x['max_action'] for x in r)
        assert (out[tag]<1e-5)==(tag!='champion_math')
    return out
if __name__=='__main__':print(evidence())

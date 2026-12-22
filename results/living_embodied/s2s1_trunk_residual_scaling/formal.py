from health import *
from statistics_plan import variants
bodies=('quad','crawler','hex')
def permit():
    for name in ['initial','protocol','training','champion','frozen','unseal','stats','body']:check(name)
    result=json.loads(Path('results/champion.json').read_text())
    assert result['champions'] and result['passed'] and len(result['arms'])==4
def unseen(seed):
    rng=np.random.default_rng(150000+seed)
    h=np.array([[1.,0],[0,1],[-1.,0],[0,-1]])
    heads=np.vstack([h,(h+np.roll(h,-1,axis=0))/np.sqrt(2)])
    ix=np.r_[rng.permutation(16),16+rng.permutation(16),rng.permutation(32),rng.permutation(32)]
    seq=np.c_[.22*heads[ix//4],2*h[[0,2,1,3]][ix%4]]
    assert all(len(np.unique(s,axis=0))==32 for s in np.split(seq,3))
    return seq
def blind(lib,champs,replay=False):
    permit()
    seeds=np.arange(8101,8133)
    plans=np.stack([unseen(s) for s in seeds])
    for body in bodies:
        for name,(a,m,mode) in variants.items():
            path=f'raw/blind_{body}_{name}.npz'
            data=run(lib,body,a,m,mode,seeds,plans,np.repeat(champs[a:a+1],32,0),False)
            archive(path,data,replay)
            print(utc(),body,name,flush=True)
if __name__=='__main__':blind(build('blind'),np.load('raw/champions.npz')['dna'])

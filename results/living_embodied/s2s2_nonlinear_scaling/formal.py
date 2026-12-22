from health import *
from statistics_plan import variants
from streams import SLOPE
bodies=('quad','crawler','hex')
def permit():
    for name in ['before','initial','protocol','training','champion','frozen','clearance','unseal']:check(name)
    result=json.loads(Path('results/champion.json').read_text())
    assert result['champions'] and result['passed'] and len(result['arms'])==4
def unseen(seed,external):
    rng=np.random.default_rng(350000+seed)
    axes=np.vstack((np.eye(3),-np.eye(3)))
    diagonal=np.array([[x,y,0] for x in [-1,1] for y in [-1,1]])/np.sqrt(2)
    arcs=np.array([[1,0,1],[-1,0,-1]])
    goals=np.vstack((axes,diagonal,arcs))*[.22,.22,.16]
    # All three XMLs put the two front legs on the first four joint motors.
    fields=[(-SLOPE,0,15)] if external else [(0,0,0),(0,SLOPE,0),(0,-SLOPE,0)]
    states=np.array([[*g,*f] for g in goals for f in fields])
    n=len(states)
    p=np.vstack([rng.permutation(states[:n//2]),rng.permutation(states[n//2:])])
    seq=np.vstack([p,rng.permutation(states),rng.permutation(states)])
    assert all(len(np.unique(s,axis=0))==n for s in np.split(seq,3))
    return seq
def blind(lib,champs,replay=False):
    permit()
    seeds=np.arange(8101,8133)
    for suite in ['core','external']:
        plans=np.stack([unseen(s,suite=='external') for s in seeds])
        for body in bodies:
            for name,(a,m,mode) in variants.items():
                path=f'raw/{suite}_{body}_{name}.npz'
                data=run(lib,body,a,m,mode,seeds,plans,np.repeat(champs[a:a+1],32,0),False)
                archive(path,data,replay)
                print(utc(),suite,body,name,flush=True)
if __name__=='__main__':
    permit()
    blind(build('blind'),np.load('raw/champions.npz')['dna'])
    from analysis import analyze
    result=analyze(bodies)
    Path('results/audit.json').write_text(json.dumps(result,indent=2))
    print(result)

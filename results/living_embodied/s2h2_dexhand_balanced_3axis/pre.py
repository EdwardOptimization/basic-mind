from physics import *
from streams import schedule,balance
import json
def read(s):return json.loads(Path('results/'+s+'.json').read_text())
def check():
    total=0; rows=[]
    for n in ('16','20'):
        a,b=read('native'+n),read('fusedwarp'+n)
        assert not b['nonfinite'] and not b['overflow_bits'] and b['ticks']==7500 and b['njmax']==96
        assert all(t['rank']==3 and t['U']==1 and min(t['std'])>=.6 and not t['warning_bits'] for t in a['streams']+b['streams'])
        assert a['injury']['max_abs']==0 and a['injury']['repaired']
        total+=a['injury']['substep_joint_checks']
        st=read('neutral')[n]['rest']
        assert st['U']==1 and st['min_contacts']>=int(n)//4 and st['initial_contacts']==0
        assert abs(np.array(st['K'])).max()<.02
        k=np.load(f'raw/shake{n}.npz')['k']
        assert k.shape==(32,2,4) and abs(k.mean(0)).max()<.02
        assert np.allclose(read('jitter')[n]['mean'],k.mean(0))
        for p in ('native','fusedwarp'):
            z=f'{p}{n}.npz'
            old=np.load(Path('../s2h1_dexhand_inhand_rotation/raw')/z)
            if p=='native':assert np.array_equal(old['stim'][:T],stimulus(int(n)))
            std=np.array([[t['std'] for t in stats(v)] for v in (old['log'][:,:4*T],np.load('raw/'+z)['log'])]).mean(1)
            assert (std[1,:2]>std[0,:2]).all()
            rows.append(std)
    avg=np.mean(rows,0)
    cv=avg.std(1)/avg.mean(1)
    assert cv[1]<cv[0] and total==40000
    m=read('math')
    assert len(m)==12 and all(r['perm']==r['gpu_perm']==r['v_all_state']==0 and r['max_action']<1e-5 and r['scale']<.01 and r['spread']<1e-10 for r in m)
    assert len(read('static'))==4 and all(t==dict(steps=1,contacts=0,penetration=False,warnings=0) for t in read('static').values())
    for g in range(1,121):
        s=schedule(32000+g)
        assert (np.bincount(s[:12])==2).all() and (np.bincount(s[12:])==3).all()
    assert balance(np.zeros(3))==0 and abs(balance(np.full(3,.25))-.25)<1e-14
    return dict(rows=np.array(rows).tolist(),mean=avg.tolist(),cv=cv.tolist(),injury=total,max_action=max(r['max_action'] for r in m),max_scale=max(r['scale'] for r in m),max_spread=max(r['spread'] for r in m))
if __name__=='__main__':
    r=check();print(r);Path('results/gate0.json').write_text(json.dumps(r,indent=2))

import runtime,json,numpy as np
from pathlib import Path
def read(s):return json.loads(Path('results/'+s+'.json').read_text())
def check():
    total=0
    for n in ('16','20'):
        a,b=read('native'+n),read('fusedwarp'+n)
        assert not b['nonfinite'] and not b['overflow_bits'] and b['ticks']==9000
        assert all(t['rank']==3 and t['U']==1 and min(t['std'])>=.6 and not t['warning_bits'] for t in a['streams']+b['streams'])
        assert a['injury']['max_abs']==0 and a['injury']['repaired']
        total+=a['injury']['substep_joint_checks']
        st=read('neutral')[n]['rest']
        assert st['U']==1 and st['min_contacts']>=int(n)//4-1 and st['initial_contacts']==0
        assert max(abs(np.array(st['K'])))<.02
        k=np.load(f'raw/shake{n}.npz')['k']
        assert k.shape==(32,2) and max(abs(k.mean(0)))<.02
        assert np.allclose(read('jitter')[n]['mean'],k.mean(0))
    assert total==40000
    m=read('math')
    assert len(m)==12 and all(r['perm']==r['gpu_perm']==r['v_all_state']==0 and r['max_action']<1e-5 and r['scale']<.01 and r['spread']<1e-10 for r in m)
    assert read('static')==dict(steps=1,nu=24,nv=30,contacts=0,penetration=False,warnings=0)
    print('PASS',max(r['max_action'] for r in m),max(r['scale'] for r in m))
if __name__=='__main__':check()

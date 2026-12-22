import runtime,json
from pathlib import Path
def read(s):return json.loads(Path('results/'+s+'.json').read_text())
def check():
    total=0
    for n in (16,20):
        a,b=read('native'+str(n)),read('fusedwarp'+str(n))
        assert not b['nonfinite'] and not b['overflow_bits'] and b['ticks']==9000
        assert all(t['rank']==6 and t['U']==1 and not t['warning_bits'] for t in a['streams']+b['streams'])
        assert a['injury']['max_abs']==0 and a['injury']['repaired']
        total+=a['injury']['substep_joint_checks']
    assert total==40000
    m=read('math')
    assert len(m['groups'])==36 and m['permutations_per_case']==48 and m['ticks']==500
    assert m['spread']<1e-10 and m['v_full_state_cpu']==m['v_full_state_gpu']==0
    assert all(i['max_abs_action']<1e-5 and not i['active_mismatch'] and i['perm']<1e-15 for i in m['groups'])
    scale=max(max(v) for i in m['groups'] for v in i['scale_relL2_self_target_E'].values())
    assert scale<.01
    assert min(read('recruit').values())>20
    print('PASS',scale)
if __name__=='__main__':check()

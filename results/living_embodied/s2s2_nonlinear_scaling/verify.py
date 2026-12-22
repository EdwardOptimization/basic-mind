"""Replay from frozen source and compressed observations. Timing samples are not deterministic."""
import os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
import runtime
venv=root.parents[2]/'.venvs/gpu_physics'
if Path(sys.prefix)!=venv:
    os.execv(str(venv/'bin/python3'),['python3','-B',str(root/'verify.py')])
assert __debug__
import csv,json,zipfile
from formal import permit,build,select,blind,bodies,variants,check
from analysis import analyze
from replay import replay,np
import mujoco as mj

def engineering():
    for stage in ('pre','champion'):
        v=json.load(open('results/'+stage+'.json'))
        assert v['passed'] and v['ticks']==500 and not v['failures']
        for a,x in v['arms'].items():
            assert x['permutations']==x['imu_permutations']==48
            assert x['perm_error']==x['imu_error']==x['v_injection']==x['gpu_v_injection']==0
            assert max(y['full'] for y in x['scaling'])<.01
            assert max(y['action'] for y in x['parity'].values())<1e-5
            if a in 'BD':assert np.ptp(x['uniform_remodel_total'])<1e-10
    for b in bodies:
        m=mj.MjModel.from_xml_path('raw/'+b+'.xml')
        assert m.opt.cone==1 and m.opt.timestep==.005
        positions=[]
        for j in m.actuator_trnid[:,0]:
            k=m.jnt_bodyid[j]
            while m.body_parentid[k]>1:k=m.body_parentid[k]
            positions.append(m.body_pos[k,:2])
        assert sum(1<<i for i,p in enumerate(positions) if p[0]>0)==15
        if b=='hex':continue
        a=np.load('raw/probe_'+b+'.npz')['data']
        old=np.load('gate0_before_fslow/raw/probe_'+b+'.npz')['data']
        assert np.all(old[4::5,3]==15) and np.all(a[4::5,3]<=4)
        assert np.array_equal(a[:,7],old[:,7]) and a[2::5,3].min()>28
        for kind in (0,1):
            y=a[kind::5]
            assert not y[:,0].any() and max(abs(y[:,1:3].mean(0)))<.02
            assert np.allclose(y[:,1],y[:,16:34].mean(1)) and np.allclose(y[:,2],y[:,34:64].mean(1))
        assert not a[:,5].any() and a[:,4].sum()==89600

def independent():
    rows={(r['scope'],r['variant'],int(r['seed'])):r for r in csv.DictReader(open('results/per_seed.csv'))}
    count=0
    for suite,n in [('core',36),('external',12)]:
        for b in bodies:
            common=None
            for name in variants:
                with np.load(f'raw/{suite}_{b}_{name}.npz') as d:
                    y=d['blocks']
                    p=d['plans']
                    if common is None:common=p
                    assert np.array_equal(p,common)
                    assert np.array_equal(d['seeds'],np.arange(8101,8133))
                    assert np.all(abs(y[:,:,1:3])<=1+1e-10)
                    if n==12:assert np.all(p[:,:,3:]==[-2.5,0,15])
                    else:assert not p[:,:,[3,5]].any() and (np.sort(p[:,:36,4],axis=1)==np.repeat([-2.5,0,2.5],12)).all()
                    trace=d['trace']
                    assert not d['checks'][:,0].any()
                    for i in range(32):
                        a=rows[suite+'_'+b,name,8101+i]
                        end=y[i,-n:]
                        values=dict(U=trace[i,:,3].mean(),active_read=trace[i,-1,0],
                          K_fast=sum(y[i,n:2*n,1])/n,K_read_signed=sum(end[:,1])/n,
                          cos_read=sum(end[:,2])/n,pass_read=sum(float(k>=.2 and c>=.5) for k,c in end[:,1:3])/n)
                        assert all(abs(float(a[k])-v)<1e-13 for k,v in values.items())
                        count+=1
    return count

def main():
    permit()
    if Path('checksums.sha256').exists():check('checksums')
    engineering()
    panel,audit=replay()
    assert audit[:,:,0].sum()==1638400
    print('PGPE 100 generations OK',flush=True)
    lib=build('independent')
    champs,wins=select(lib,panel,True)
    with np.load('raw/champions.npz') as d:
        assert np.array_equal(wins,d['scores'][...,4].mean((2,3)).argmax(1))
    blind(lib,champs,True)
    result=analyze(bodies,verify=True)
    assert result==json.load(open('results/audit.json'))
    assert independent()==5760
    assert result['cut_checks']==(36+12)*375*4*32*4*3 and result['max_torque']==0
    for f in Path('raw').glob('*.npz'):
        with zipfile.ZipFile(f) as z:assert all(i.compress_type==zipfile.ZIP_DEFLATED for i in z.infolist())
    print('PASS',json.dumps(result),flush=True)
if __name__=='__main__':main()

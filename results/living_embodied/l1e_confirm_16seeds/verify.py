"""Standalone replay and independent statistical checks. Run with python3 -B verify.py."""
from run_confirm import check_lock, blocked
from common import *
from synergy_stream import Stream
from multiprocessing import Pool
from analyze import tables, outcomes, arms, seeds, resources
from scipy import stats
import mujoco

def bits(a,b):
    assert a.tobytes()==b.tobytes()

def state(d,expected):
    bits(d.qpos,expected[:15])
    bits(d.qvel,expected[15:29])
    bits(d.qacc,expected[29:])

def replay(pair):
    s,k=pair
    torch.Tensor.backward=torch.autograd.backward=torch.autograd.grad=blocked
    torch.set_grad_enabled(False)
    with np.load(f'raw/{s}_{k}.npz') as file:
        z=dict(file)
    assert all(np.isfinite(v).all() for v in z.values())
    if k==1:
        with np.load(f'raw/{s}_3.npz') as other:
            bits(z['xi'],other['xi'])
    q,shadow=Quad(s),Quad(s)
    x=q.reset()
    shadow.reset()
    rng=np.random.default_rng(73000+s)
    changes=rng.normal(size=(12000,2))
    noise,force=weather(s,16500)
    gate=Gate(8)
    learner=Stream(8,128,basis_load(),s,dense=k==2,learn=k<=2)
    def hook(d,j):
        state(d,z['sub'][i,j])
        if hurt:
            m=shadow.m if d is shadow.d else q.m
            assert m.actuator_gear[1,0]==m.actuator_gear[3,0]==0
            assert m.dof_damping[7]==m.dof_damping[9]==10
            assert d.qfrc_actuator[7]==d.qfrc_actuator[9]==0
    q.hook=shadow.hook=hook
    for i,L in enumerate(z['log']):
        hurt=3000<=i<15000
        learner.tick()
        if k in (1,3):
            bits(learner.xi,z['xi'][i])
        # Replace torque readouts before recomputing input, never step with modified fields.
        d=q.d
        orig=d.qfrc_actuator.copy(),d.actuator_force.copy()
        d.qfrc_actuator[:]=1e6
        d.actuator_force[:]=-1e6
        alternative=q.obs()
        bits(alternative,x)
        d.qfrc_actuator[:],d.actuator_force[:]=orig
        a=alternative+noise[i]
        h,y=net(a)
        on=k!=4 and gate.check(a)
        action=learner.act(h,y) if on else np.tanh(y)
        bits(action,z['actions'][i])
        if k!=4:
            gate.predict(a,action)
        dead=(1,3) if hurt else ()
        x,v,c=q.step(action,dead,force[i])
        if i<15000:
            if hurt:
                shadow.prev[[1,3]]=changes[i-3000]
            shadow.step(action,dead,force[i])
        before=learner.w
        if on and k<=2:
            learner.update(v)
        if k!=2:
            bits(learner.w,z['weights'][i])
        if k>=3:
            assert not learner.w.any() and L[6]==0
        actual=np.array([v,c,x[24]>.7,on,L[4],q.pen,np.linalg.norm(learner.w-before),np.linalg.norm(learner.w),*q.goal])
        bits(actual,L)
        assert L[4]>0
    probe=Quad(s)
    x=probe.reset()
    learner.xi.fill(0)
    speed=0.
    same=True
    for j in range(1500):
        h,y=net(x+noise[j])
        action=learner.act(h,y) if gate.mask.any() else np.tanh(y)
        x,v,_=probe.step(action,force=force[j])
        speed+=v
        same &= (action.tobytes()==z['actions'][j].tobytes() and
                 probe.d.qpos.tobytes()==z['sub'][j,-1,:15].tobytes() and
                 probe.d.qvel.tobytes()==z['sub'][j,-1,15:29].tobytes())
    bits(np.array([speed/1500,same]),z['probe'])
    return learner.w.size

def independent(frame):
    values=np.zeros((4,16,3))
    for k in range(4):
        for i in range(16):
            with np.load(f'raw/{201+i}_{k+1}.npz') as f:
                log=f['log']
            values[k,i]=[1000*np.average(log[12000:15000,0]),log[12000:15000,1].sum(),1000*np.average(log[3000:4000,0])]
    raw=[]
    for j,(k,m) in enumerate([(2,0),(2,1),(3,0),(3,1),(1,0),(1,1),(0,2)]):
        left,right=values[0,:,m%2],values[k,:,m]
        d=left-right
        r=frame.iloc[j]
        test=stats.ttest_rel(left,right)
        nz=d[d!=0]
        ranks=(stats.rankdata(abs(nz))*2).astype(int)
        # Subset-sum multiplicities of doubled midranks
        counts=np.array([1],dtype=np.int64)
        for rank in ranks:
            counts=np.pad(counts,(0,rank))+np.pad(counts,(rank,0))
        w=counts[np.abs(2*np.arange(len(counts))-sum(ranks))>=abs(np.sign(nz)@ranks)].sum()/counts.sum()
        np.testing.assert_allclose([d.mean(),*test.confidence_interval(),test.pvalue,w],[r.delta,r.lo,r.hi,r.p_t,r.p_w],rtol=1e-12)
        raw.append([test.pvalue,w])
    adj=np.zeros((7,2))
    for col,p in enumerate(np.array(raw).T):
        for i,x in enumerate(p):
            adj[i,col]=min(1,max(v*sum(p>=v) for v in p if v<=x))
    np.testing.assert_allclose(adj,frame[['holm_t','holm_w']],rtol=1e-12)
    assert np.array_equal((adj<.05).all(axis=1)&(frame.delta>0),frame.win)

def audit():
    assert __debug__ and sha('frozen.json')=='4d36bb44d3e67c366edb283f73cac5a65d542a8f3c46e3ad5a5c15cbc60e42bc'
    cfg=check_lock()
    assert cfg['seeds']==seeds and len(list(Path('raw').glob('*.npz')))==64
    t=tables()
    for key,frame in t.items():
        assert frame.to_csv(index=False)==Path(f'results/{key}.csv').read_text()
    independent(t['contrasts'])
    assert resources()==json.loads(Path("results/latency_memory.json").read_text())
    with Pool(10) as pool:
        sizes=pool.map(replay,[(s,k) for s in seeds for k in range(1,5)],chunksize=1)
    assert sizes==[40,1032,40,40]*16
    df=t['per_seed']
    return {'integrity':'PASS','gates':outcomes(t),'lifetimes':64,'physics_substeps':4224000,
            'injury_shadow_substeps':3072000,'matched_probes':64,'matched_exact':int(t['matched_probe'].exact.sum()),
            'max_broken_generalized_torque':0.,'state_bit_differences':0,'torque_sensor_action_max_delta':0.,
            'shared_xi_bit_differences':0,'nonfinite':0,'initial_penetration':0,'max_pen_mm':df.pen_mm.max(),
            'replay_buffer':0,'backward':0,'autograd_grad':0,'mujoco_backward':0,'frozen_updates':0,
            'versions':[np.__version__,mujoco.__version__,torch.__version__]}

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--build-audit']:
        Path('results/audit.json').write_text(json.dumps(audit(),indent=2)+'\n')
    else:
        manifest=Path('checksums.sha256').read_text().splitlines()
        for line in manifest:
            digest,path=line.split('  ',1)
            assert sha(path)==digest,path
        assert audit()==json.loads(Path('results/audit.json').read_text())
        print('PASS',len(manifest),'hashes, 64 lifetimes, 4224000 substeps, 3072000 shadow steps, 64 probes, 7 dual-Holm tests')

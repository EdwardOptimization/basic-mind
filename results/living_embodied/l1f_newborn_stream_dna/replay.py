"""Independent stepper. Never calls Quad.step, Quad.obs, rig.invert or reads stored observations."""
import hashlib, json, copy, numpy as np, mujoco as mj
from quad_env import xml
from interface import Motor
from lives import path,ARMS,DEV,genome
from diagnostics import clearance
from types import SimpleNamespace

def replay(arg):
    mode,arm,seed=arg
    assert seed in DEV
    name=path(*arg)
    audit=json.load(open(name+'.json'))
    with np.load(name+'.npz') as z:
        g=z['genes'];x=z['metrics'];actions=z['actions'];lat=z['latency_ns']
    assert np.array_equal(g,genome(mode,arm)) and len(x)==len(actions)==len(lat)==36000
    assert np.percentile(lat,99)/1e6==audit['p99_ms']<.5 and np.isfinite(x).all()
    m=mj.MjModel.from_xml_string(xml());d=mj.MjData(m)
    assert m.nu==8 and m.nsensordata==0 and m.opt.timestep==.005
    assert np.all(m.actuator_gainprm[:,0]==16) and np.all(m.actuator_forcerange==[-4,4])
    assert m.opt.cone==mj.mjtCone.mjCONE_ELLIPTIC
    mj.mj_setConst(m,d);mj.mj_resetData(m,d);mj.mj_forward(m,d)
    rng=np.random.default_rng(seed);noise=np.random.default_rng(2244+seed)
    def waypoint():
        a=rng.uniform(-np.pi,np.pi)
        return d.qpos[:2]+rng.uniform(.6,1)*np.array([np.cos(a),np.sin(a)])
    goal=waypoint();last=np.zeros(8)
    def obs():
        R=d.xmat[1].reshape((3,3))
        g=goal-d.qpos[:2];t=np.arctan2(g[1],g[0])-np.arctan2(R[1,0],R[0,0])
        return np.concatenate([d.qpos[7:],d.qvel[6:]*.05,last,[R[2,2]],-R[2],d.qvel[3:6]*.2,R.T@d.qvel[:3],
                               [d.qpos[2],np.cos(t),np.sin(t),min(2,np.linalg.norm(g))]]).astype('f')
    def physical(buf):
        return b''.join(z.tobytes() for z in (buf.qpos,buf.qvel,buf.qacc_warmstart,buf.xpos,buf.xquat))
    b=Motor(g,mode,seed,arm!=ARMS[1]);v=0.;h=hashlib.sha256()
    model=SimpleNamespace(m=m,d=d)
    gap=1.;contact=0;peak=-1.;placements=[];dead=0;max_q=0.
    for t in range(36000):
        if t in (15000,19500):
            mj.mj_forward(m,d)
            a=.5*np.arctan2(d.xmat[1,3],d.xmat[1,0])
            d.qpos[2:7]=[.05,0,np.cos(a),np.sin(a),0]
            d.qvel.fill(0);d.qacc_warmstart.fill(0);mj.mj_forward(m,d)
            placements.append(d.ncon)
            assert d.ncon==0 and abs(d.xmat[1,8]+1)<1e-12
        o=obs()
        # Overwrite computed torque readouts, never apply external force.
        d.qfrc_actuator[:]=noise.normal(size=m.nv)*1e5
        d.actuator_force[:]=noise.normal(size=8)*1e5
        assert o.tobytes()==obs().tobytes()
        action=b.act(obs(),v).copy()
        assert action.tobytes()==actions[t].tobytes() and np.array_equal(b.diag,x[t,3:9])
        if t==0 or arm==ARMS[1]:assert not b.diag[2:5].any()
        start=np.linalg.norm(goal-d.qpos[:2]);d.ctrl[:]=last*.68
        if t==24000:
            m.actuator_gear[[1,3],0]=0;m.dof_damping[[7,9]]=10
            twin=copy.copy(d)
        if t>=24000:
            twin.ctrl[:]=d.ctrl;twin.ctrl[[1,3]]+=noise.normal(size=2)*30
        for j in range(4):
            mj.mj_step(m,d)
            buf=physical(d);h.update(buf)
            if 15000<=t<24000:
                gap=min(gap,clearance(model));peak=max(peak,d.xmat[1,8])
                max_q=max(max_q,max(abs(d.qpos[7:])))
                contact+=int(any(i==0 and k>=2 for i,k in d.contact.geom))
            if t>=24000:
                mj.mj_step(m,twin)
                assert m.actuator_gear[1,0]==m.actuator_gear[3,0]==0. and m.dof_damping[7]==m.dof_damping[9]==10.
                assert d.qfrc_actuator[7]==d.qfrc_actuator[9]==twin.qfrc_actuator[7]==twin.qfrc_actuator[9]==0.
                assert buf==physical(twin)
                dead+=1
        last=action
        stop=np.linalg.norm(goal-d.qpos[:2]);cap=int(stop<.22)
        if cap:goal=waypoint()
        speed=(start-stop)*50
        new=obs();u=float(new[24])
        v=(.65 if mode==1 else 1)*speed*((1+u)/2)*((1+u)/2)+(.18 if mode==2 else .05)*(u-1)+(7 if mode==2 else 1.2)*(u-float(o[24]))
        assert np.array_equal(x[t,:3],[speed*1000,cap,u])
        assert np.array_equal(x[t,9:],[v,max(abs(new[:8])),float(new[34]),np.hypot(*d.qvel[3:5]),max(abs(d.ctrl))])
    assert h.hexdigest()==audit['hash'] and placements==audit['initial_ncon']==[0,0]
    assert dead==audit['dead_substeps']==48000 and audit['max_torque']==0. and contact==audit['leg_ground_substeps']
    assert not d.warning.number.any()
    return dict(mode=mode,arm=arm,seed=seed,p99_ms=audit['p99_ms'],torque_noise_hash=h.hexdigest(),
                min_gap_m=float(gap),peak_up=float(peak),peak_joint=float(max_q),contacts=contact,shadow_steps=dead,bit_diff=0)
if __name__=='__main__':
    from lives import arguments
    from multiprocessing import Pool
    with Pool(12) as pool:
        result=pool.map(replay,arguments(range(3)),chunksize=1)
    json.dump(result,open('results/replays.json','w'),indent=2)

import runtime
import numpy as np
import mujoco as mj
from pathlib import Path

DT=.005
T=9000
def model(n):
    assert n in (16,20)
    m=mj.MjModel.from_xml_path(f'raw/hand{n}.xml')
    assert abs(m.body_mass[1]-.060)<1e-12
    assert (m.nu,m.nv,m.opt.cone,m.opt.timestep)==(n,n+6,1,DT)
    return m
def stimulus(n):
    rng=np.random.default_rng(1050+n)
    t=np.arange(T)[:,None,None]*.02
    f=rng.uniform(.65,2.5,(2,n))
    a=rng.uniform(0,2*np.pi,(2,n))
    sine=np.sin(2*np.pi*f*t+a)
    eta=rng.standard_normal(sine.shape)
    for j in range(1,T):eta[j]=.85*eta[j-1]+.527*eta[j]
    return (.32*(.76*sine+.24*np.tanh(eta))).astype('f')
def native(n):
    m=model(n)
    rows=[]
    for stim in stimulus(n).transpose(1,0,2):
        d=mj.MjData(m)
        log=np.empty((4*T,12))
        for t in range(4*T):
            d.ctrl[:]=stim[t//4]
            mj.mj_step(m,d)
            q=d.qpos[3:7]
            R=np.empty(9)
            mj.mju_quat2Mat(R,q)
            log[t]=[*d.qvel[:3],*(R.reshape(3,3)@d.qvel[3:6]),*d.qpos[:3],d.ncon,d.nefc,sum(map(int,d.warning.number))]
            assert all(np.isfinite(u).all() for u in (d.qvel,d.qpos,d.qacc,d.qfrc_actuator))
        rows.append(log)
    return np.stack(rows)
def sever(m,mask):
    for j in range(m.nu):
        bad=(mask>>j)&1
        m.actuator_gear[j,0]=0 if bad else 1
        m.dof_damping[6+j]=.48 if bad else .024
def injury(n):
    m=model(n)
    stim=stimulus(n)[:,0]
    d=mj.MjData(m)
    rng=np.random.default_rng(800+n)
    counts=0
    ids=[]
    for k in [0,n,3,4,0]:
        idx=rng.choice(n,k,replace=False)
        ids.append(idx.tolist())
        sever(m,sum(1<<int(j) for j in idx))
        for t in range(800):
            d.ctrl[:]=stim[t//4]
            mj.mj_step(m,d)
            assert (d.qfrc_actuator[6+idx]==0.).all() and not d.warning.number.any()
            counts+=k
    assert np.any(d.qfrc_actuator[6:]!=0)
    return dict(joints=ids,substep_joint_checks=counts,max_abs=0.,repaired=True)
def stats(log):
    assert np.isfinite(log).all()
    out=[]
    for row in log:
        v=row[200:,3:6]
        x,y,z=row[:,6:9].T
        cov=np.cov(v.T)
        out.append(dict(rank=int(np.linalg.matrix_rank(cov)),std=np.sqrt(cov.diagonal()).tolist(),
            covariance=cov.tolist(),eigenvalues=np.linalg.eigvalsh(cov).tolist(),
            U=float(np.mean((x*x+y*y<.085**2)&(z>.015)&(z<.135))),
            peak_contacts=int(row[:,9].max()),peak_constraints=int(row[:,10].max()),warning_bits=int(np.bitwise_or.reduce(row[:,11].astype(int)))))
    return out
if __name__=='__main__':
    import json
    for n in (16,20):
        log=native(n)
        print(n,stats(log))
        np.savez_compressed(f'raw/native{n}.npz',log=log,stim=stimulus(n))
        Path(f'results/native{n}.json').write_text(json.dumps(dict(streams=stats(log),injury=injury(n)),indent=2))

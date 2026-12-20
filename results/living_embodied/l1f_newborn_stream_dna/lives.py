import time, json, hashlib, multiprocessing as mp, sys, csv
import numpy as np, mujoco as mj
from rig import create,invert,BAD,DEV
from interface import Motor,dopamine

ARMS=('Newborn-StreamDNA','Babble-Only','Newborn-RandomDNA')
S1,F2,S3,END=15000,19500,24000,36000
COLS='speed cap up sigma tau mu_norm w_norm dw_norm delta v max_q z tilt_omega ctrl_abs'.split()
def genome(mode,arm):
    if arm==ARMS[2]:
        return np.random.default_rng(47771+mode).normal(0,.65,40).astype('f')
    return np.load('raw/evo%d_archive.npz'%mode)['champions'][-1].copy()

def path(mode,arm,seed):
    return 'raw/m%d_%s_%d'%(mode,arm,seed)
def state(d):
    return d.qpos.tobytes()+d.qvel.tobytes()+d.qacc_warmstart.tobytes()+d.xpos.tobytes()+d.xquat.tobytes()

def life(arg):
    mode,arm,seed=arg
    assert seed in DEV and arm in ARMS
    q=create(seed)
    g=genome(mode,arm)
    b=Motor(g,mode,seed,arm!=ARMS[1])
    data=np.empty((END,len(COLS))); timings=np.empty(END); actions=np.empty((END,8))
    o=q.obs();v=0.;checks=[];contacts=0;torque=0.;badsteps=0;h=hashlib.sha256()
    m=q.m
    def hook(d,sub):
        nonlocal contacts,torque,badsteps
        if S1<=i<S3:contacts+=int(any(p[1]>1 and p[0]==0 for p in d.contact.geom))
        if i>=S3:
            badsteps+=1
            assert m.actuator_gear[1,0]==m.actuator_gear[3,0]==0 and m.dof_damping[7]==m.dof_damping[9]==10
            torque=max(torque,abs(d.qfrc_actuator[7]),abs(d.qfrc_actuator[9]))
        h.update(state(d))
    q.hook=hook
    for i in range(END):
        if i in (S1,F2):
            checks.append(invert(q));o=q.obs()
        t=time.perf_counter_ns()
        a=b.act(o,v)
        timings[i]=time.perf_counter_ns()-t
        if i==0:assert (b.diag[2:5]==0).all()
        actions[i]=a
        old=float(o[24])
        o,s,c=q.step(a,BAD if i>=S3 else ())
        u=float(o[24]);v=dopamine(mode,old,u,s)
        data[i]=(s*1000,c,u,*b.diag,v,max(abs(o[:8])),float(o[34]),np.hypot(*q.d.qvel[3:5]),max(abs(q.d.ctrl)))
    assert np.isfinite(data).all() and not torque and not q.d.warning.number.any()
    name=path(*arg)
    np.savez(name+'.npz',metrics=data,actions=actions,latency_ns=timings,genes=g)
    audit=dict(mode=mode,arm=arm,seed=seed,hash=h.hexdigest(),initial_ncon=checks,leg_ground_substeps=contacts,dead_substeps=badsteps,max_torque=float(torque),p99_ms=np.percentile(timings,99)/1e6)
    with open(name+'.json','w') as f:json.dump(audit,f)
    return summary(arg,data,audit)

def summary(arg,x,audit):
    mode,arm,seed=arg
    s,c,u,amp,tau,mu,w,dw,de,v,q,z,rate,ctrl=x.T
    row=dict(mode=mode,arm=arm,seed=seed)
    for label,sl in [('early',slice(0,1500)),('late',slice(S1-3000,S1)),('s1',slice(S1)),('f1',slice(S1,F2)),('f2',slice(F2,S3)),('inj_early',slice(S3,S3+1500)),('inj_late',slice(-3000,None))]:
        for k,y,op in [('mm_s',s,np.mean),('caps',c,np.sum),('upright',u>.7,np.mean),('sigma',amp,np.mean),('tau_steps',tau,np.mean),('w_norm',w,np.mean),('max_up',u,np.max)]:
            row[label+'_'+k]=op(y[sl])
    row['anneal']=row['late_sigma']/row['early_sigma']
    for k,start in enumerate((S1,F2),1):
        ok=np.flatnonzero(np.convolve((u[start:start+4500]>.7).astype(int),np.ones(50,dtype=int),'valid')==50)
        row[f'flip{k}']=int(len(ok)>0)
        row[f't{k}_s']=(ok[0]+50)/50 if len(ok) else ''
        row[f'recovery{k}_mm_s']=np.mean(s[start+ok[0]+50:start+4500]) if len(ok) and ok[0]<4450 else ''
    row.update(leg_ground_substeps=audit['leg_ground_substeps'],p99_ms=audit['p99_ms'])
    return row
def arguments(modes):
    return [(m,a,s) for m in modes for a in ARMS for s in DEV]
def write(name,rows):
    with open('results/'+name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    with mp.Pool(10) as pool:
        for m in map(int,sys.argv[1:]):
            rows=pool.map(life,arguments([m]),chunksize=1)
            for r in rows:print(*[r[k] for k in ['mode','arm','seed','late_mm_s','s1_caps','flip1','f1_max_up','anneal','p99_ms']],flush=True)
            write('dev%d'%m,rows)

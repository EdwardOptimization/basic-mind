import runtime
import numpy as np, time, json, subprocess,sys
from pathlib import Path
import warp as wp
import mujoco_warp as mw
from physics import mj,model,stimulus,stats,T
from warp_brain import Brain,A,T as Tensor,I
wp.set_module_options({'enable_backward':False})
Ints=wp.array(dtype=int)

@wp.func
def rotation(q:A,i:int):
    return wp.quat_to_matrix(wp.quat(q[i,4],q[i,5],q[i,6],q[i,3]))

@wp.kernel
def monitor(q:A,v:A,acc:A,torque:A,ov:Ints,ncon:Ints,nefc:Ints,err:I,n:int,rec:Tensor,tick:Ints,step:int,record:int):
    i=wp.tid()
    err[i,0]=wp.max(err[i,0],ncon[0])
    err[i,1]=wp.max(err[i,1],nefc[i])
    err[i,2]=err[i,2]|ov[i]
    bad=not wp.isfinite(q[i,n+6])
    for j in range(n+6):
        if not wp.isfinite(q[i,j]) or not wp.isfinite(v[i,j]) or not wp.isfinite(acc[i,j]) or not wp.isfinite(torque[i,j]):
            bad=True
    if bad:
        err[i,3]+=1
    if record!=0:
        t=4*tick[0]+step
        R=rotation(q,i)
        for j in range(3):
            rec[i,t,j]=v[i,j]
            rec[i,t,3+j]=R[j,0]*v[i,3]+R[j,1]*v[i,4]+R[j,2]*v[i,5]
            rec[i,t,6+j]=q[i,j]
        rec[i,t,9]=float(ncon[0])
        rec[i,t,10]=float(nefc[i])
        rec[i,t,11]=float(ov[i])

@wp.kernel
def advance(tick:Ints):
    tick[0]+=1

@wp.kernel
def excite(ctrl:A,drive:Tensor,tick:Ints,n:int):
    i=wp.tid()
    for j in range(n):
        ctrl[i,j]=drive[tick[0],i,j]

@wp.kernel
def sense(q:A,v:A,n:int,tick:Ints,x:A,prev:A,noise:A,cmd:A,go:A,score:A):
    i=wp.tid()
    t=tick[0]
    rng=wp.rand_init(t+tick[1]*10000,(i//4)%512+(i//4096)*512)
    for j in range(n):
        x[j,i]=q[i,j+7]
        x[n+j,i]=v[i,j+6]
        x[2*n+j,i]=prev[j,i]
        noise[j,i]=wp.randn(rng)
    R=rotation(q,i)
    y=3*n
    for j in range(3):
        x[y+j,i]=v[i,j]
        x[y+3+j,i]=R[j,0]*v[i,3]+R[j,1]*v[i,4]+R[j,2]*v[i,5]
        x[y+6+j,i]=q[i,j]
        x[y+9+j,i]=-R[2,j]
    x[y+12,i]=R[0,0]
    x[y+13,i]=R[0,1]
    dot=float(0.0)
    vv=float(0.0)
    zz=float(0.0)
    for j in range(6):
        z=go[t,j]
        cmd[j,i]=z
        a=0.045 if j>=3 else 1.0
        s=x[y+j,i]
        dot+=a*a*s*z
        vv+=a*a*s*s
        zz+=a*a*z*z
    if t%375==0:
        score[3,i]=score[2,i]
        score[2,i]=0.0
    if q[i,0]*q[i,0]+q[i,1]*q[i,1]<0.007225 and q[i,2]>0.015 and q[i,2]<0.135:
        score[0,i]+=1.0
        if zz>0.0:
            match=wp.max(0.0,2.0*dot/(vv+zz))
            score[1,i]+=match
            score[2,i]+=match
        elif score[3,i]>=75.0:
            score[1,i]+=0.0001/(0.0001+vv)

@wp.kernel
def drive_hand(n:int,action:A,ctrl:A):
    i=wp.tid()
    for j in range(n):
        ctrl[i,j]=0.32*action[j,i]

def train_go():
    base=np.eye(6)
    targets=np.vstack((base,-base,np.zeros(6),[1,0,0,0,1,0],[0,-1,0,1,0,0],[0,0,1,0,0,-1]))
    targets*=np.array([.025,.025,.009,.55,.55,.55])
    return np.repeat(targets[np.r_[0:16,0:8]],375,axis=0).astype('f')
def init():
    assert (mj.__version__,mw.__version__,wp.__version__)==('4.2.0','4.2.0','1.20.1')
    wp.init()
    wp.set_device('cuda:0')
    assert '5080' in wp.get_device().name
def memory():
    return list(map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(',')))
def optimized(n):
    assert n in (16,20)
    xml=Path(f'raw/hand{n}.xml').read_text()
    c=mj.MjModel.from_xml_string(xml.replace('<compiler ', '<compiler fusestatic="true" '))
    base=model(n)
    assert c.nbody==base.nbody-10 and c.ngeom==base.ngeom
    def geom(m):
        d=mj.MjData(m)
        mj.mj_forward(m,d)
        return sorted([tuple(np.round(np.r_[p,r,s],12)) for p,r,s in zip(d.geom_xpos,d.geom_xmat,m.geom_size)])
    assert geom(c)==geom(base)
    return c
def run(n,W,record=False):
    assert n in (16,20)
    c=optimized(n)
    c.opt.cone=0
    m=mw.put_model(c)
    m.opt.warn_overflow=0
    nj=64
    nc=16*W
    d=mw.make_data(c,nworld=W,njmax=nj,naconmax=nc)
    tick=wp.zeros(2,dtype=int)
    err=wp.zeros((W,4),dtype=int)
    rec=wp.zeros((W,4*T if record else 1,12))
    if record:
        stim=wp.array(stimulus(n))
    else:
        b=Brain(W,n,'hand')
        dna=np.random.default_rng(452).normal(0,.35,(W//4,72)).astype('f').repeat(4,0)
        arm=np.arange(W,dtype='i')%4
        dna[:,71]=0
        dna[arm<2,70]=0
        b.birth(dna,arm)
        b.flags.fill_(1)
        go=wp.array(train_go())
        score=wp.zeros((4,W))
    def cycle():
        if record:
            wp.launch(excite,W,[d.ctrl,stim,tick,n])
        else:
            wp.launch(sense,W,[d.qpos,d.qvel,n,tick,b.x,b.out,b.eps,b.cmd,go,score])
            b.tick()
            wp.launch(drive_hand,W,[n,b.out,d.ctrl])
        for j in range(4):
            mw.step(m,d)
            wp.launch(monitor,W,[d.qpos,d.qvel,d.qacc,d.qfrc_actuator,d.overflow,d.nacon,d.nefc,err,n,rec,tick,j,int(record)])
        wp.launch(advance,1,[tick])
    mw.reset_data(m,d)
    mw.forward(m,d)
    cycle()
    wp.synchronize()
    stream=wp.Stream()
    with wp.ScopedStream(stream):
        with wp.ScopedCapture() as capture:cycle()
        def block(L):
            wp.synchronize()
            start=time.perf_counter()
            for _ in range(L):wp.capture_launch(capture.graph)
            wp.synchronize()
            return time.perf_counter()-start
        if record:
            times=[block(T-1)]
        else:
            block(99)
            times=[block(890) for _ in range(10)]
    mem=memory()
    e=err.numpy().max(axis=0)
    out=dict(n=n,W=W,peak_global_contacts=int(e[0]),naconmax=nc,peak_constraints=int(e[1]),njmax=nj,
             overflow_bits=int(e[2]),nonfinite=int(e[3]),ticks=int(tick.numpy()[0]),memory_MiB=mem[0],total_MiB=mem[1],seconds=times)
    if record:
        log=rec.numpy()
        np.savez_compressed(f'raw/fusedwarp{n}.npz',log=log)
        out['streams']=stats(log)
    else:
        out.update(Msteps_s=35600*W/sum(times)/1e6,active_max=int(b.h.numpy()[7].max()),U=float(score.numpy()[0].mean()/out['ticks']),
                   brain_finite=all(bool(np.isfinite(a.numpy()).all()) for a in (b.syn,b.ch,b.osc,b.cen,b.h,b.out,b.agc,b.f,b.cost,score)),
                   brain_flags=int(b.h.numpy()[9].max()))
    print(out,flush=True)
    Path('results/'+(f'fusedwarp{n}' if record else f'fusedbench{n}_{W}')+'.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    init()
    n,W=map(int,sys.argv[1:])
    run(n,W or 2,not W)

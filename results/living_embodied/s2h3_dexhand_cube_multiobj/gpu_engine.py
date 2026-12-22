import runtime
import numpy as np, time, json, subprocess,sys
from pathlib import Path
import warp as wp
import mujoco_warp as mw
import tight
from physics import mj,model,stimulus,stats,T
from warp_brain import Brain,A,T as Tensor,I
wp.set_module_options({'enable_backward':False})
Ints=wp.array(dtype=int)

@wp.func
def rotation(q:A,i:int):
    return wp.quat_to_matrix(wp.quat(q[i,4],q[i,5],q[i,6],q[i,3]))

@wp.kernel
def monitor(q:A,v:A,acc:A,torque:A,ov:Ints,ncon:Ints,nefc:Ints,niter:Ints,err:I,n:int,rec:Tensor,tick:Ints,step:int,record:int):
    i=wp.tid()
    err[i,0]=wp.max(err[i,0],ncon[0])
    err[i,1]=wp.max(err[i,1],nefc[i])
    err[i,2]=err[i,2]|ov[i]
    err[i,4]=wp.max(err[i,4],niter[i])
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
def sense(q:A,v:A,load:A,n:int,tick:Ints,x:A,prev:A,noise:A,cmd:A,go:A,score:A):
    i=wp.tid()
    t=tick[0]
    rng=wp.rand_init(t+tick[1]*10000,tick[2]+(i//2)%(512//tick[3]) * tick[3]+(i//(2048//tick[3]))*512)
    for j in range(n):
        x[j,i]=q[i,j+7]
        x[n+j,i]=v[i,j+6]
        x[2*n+j,i]=prev[j,i]
        x[3*n+j,i]=load[i,j+6]
        noise[j,i]=wp.randn(rng)
    R=rotation(q,i)
    y=4*n
    dot=float(0.0)
    vv=float(0.0)
    zz=float(0.0)
    for j in range(3):
        w=R[j,0]*v[i,3]+R[j,1]*v[i,4]+R[j,2]*v[i,5]
        x[y+j,i]=w
        x[y+3+j,i]=q[i,j]
        x[y+6+j,i]=-R[2,j]
        z=go[t,j]
        cmd[j,i]=z
        dot+=w*z
        vv+=w*w
        zz+=z*z
    x[y+9,i]=v[i,0]
    x[y+10,i]=v[i,1]
    if q[i,0]*q[i,0]+q[i,1]*q[i,1]<0.007225 and q[i,2]>0.015 and q[i,2]<0.135:
        score[0,i]+=1.0
        k=2.0*dot/(vv+zz+1.0e-8)
        if t<4800:
            if t%400>=20:
                score[1+t//400,i]+=k
        elif (t-4800)%150>=10:
            score[13+(t-4800)//150,i]+=k

@wp.kernel
def drive_hand(n:int,action:A,ctrl:A):
    i=wp.tid()
    for j in range(n):
        ctrl[i,j]=0.32*action[j,i]

from streams import train_go
def init():
    assert (mj.__version__,mw.__version__,wp.__version__)==('4.2.0','4.2.0','1.20.1')
    wp.init()
    wp.set_device('cuda:0')
    assert '5080' in wp.get_device().name
def memory():
    return list(map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(',')))
def optimized(n,obj="Sphere"):
    assert n in (16,20)
    xml=Path(f'raw/{obj}{n}.xml').read_text()
    c=mj.MjModel.from_xml_string(xml.replace('<compiler ', '<compiler fusestatic="true" '))
    base=model(n,obj)
    assert c.nbody==base.nbody-10 and c.ngeom==base.ngeom
    def geom(m):
        d=mj.MjData(m)
        mj.mj_forward(m,d)
        return sorted([tuple(np.round(np.r_[p,r,s],12)) for p,r,s in zip(d.geom_xpos,d.geom_xmat,m.geom_size)])
    assert geom(c)==geom(base)
    return c

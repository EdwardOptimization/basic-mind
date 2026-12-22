import runtime
import warp as wp
from warp_brain import A,I,T
wp.set_module_options({"enable_backward":False})
Q=wp.array2d(dtype=wp.quat)
@wp.kernel
def command(state:I,jobs:I,cmd:A,go:T):
    i=wp.tid()
    for j in range(3):
        cmd[j,i]=go[jobs[i,1],state[i,0],j]
    cmd[3,i]=0.0

@wp.kernel
def update(st:I,cmd:A,slots:I,val:A,v:A,q:Q):
    i=wp.tid()
    t=st[i,0]
    st[i,0]=t+1
    up=slots[i,4]==0
    slots[i,5]+=int(up)
    slots[i,4]=0
    if not up:
        return
    a=q[i,1]
    R=wp.quat_to_matrix(wp.quat(a[1],a[2],a[3],a[0]))
    x=R[0,0]*v[i,0]+R[1,0]*v[i,1]+R[2,0]*v[i,2]
    y=R[0,1]*v[i,0]+R[1,1]*v[i,1]+R[2,1]*v[i,2]
    z=cmd[0,i]
    w=cmd[1,i]
    r=0.275*v[i,5]
    h=1.375*cmd[2,i]
    k=2.0*(x*z+y*w+r*h)/(x*x+y*y+r*r+z*z+w*w+h*h+1.0e-8)
    if t<6750:
        if t%375>=20:
            val[i,0]+=k
    elif (t-6750)%100>=10:
        val[i,1]+=k
class Meter:
    def __init__(self,W):
        self.slots=wp.zeros((W,6),dtype=int)
        self.values=wp.zeros((W,2))
    def reset(self):
        self.slots.zero_()
        self.values.zero_()

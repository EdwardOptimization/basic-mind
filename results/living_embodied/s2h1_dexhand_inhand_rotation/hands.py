import runtime,math,hashlib
import mujoco as mj
def tangent(a,caps):
    # Analytic fingertip clearance at construction. No physics state or model.
    import numpy as np
    low,high=0.,.25
    ca,sa=math.cos(.785398),math.sin(.785398)
    for _ in range(30):
        b=.5*(low+high)
        r=.081-.032*math.cos(b)+.047*math.sin(b)
        z=.012+.032*math.sin(b)+.047*math.cos(b)-.044002
        y=r*math.sin(a)
        pt=np.array([r*math.cos(a),ca*y+sa*z,-sa*y+ca*z])
        gap=np.linalg.norm(pt)-.052
        for p,q in caps:
            e=np.subtract(q,p);d=pt-p
            gap=min(gap,np.linalg.norm(d-e*np.clip(d@e/(e@e),0,1))-.019)
        if gap>1.e-6:high=b
        else:low=b
    return math.ceil(high*1.e6)*1.e-6
from runtime import XML

def xml(n,tilt=None):
    caps=[]
    assert n in (16,20,24)
    lines=['''<mujoco>
<compiler angle="radian"/>
<option timestep=".005" cone="elliptic" solver="Newton" iterations="8" integrator="implicitfast"/>
<default>
 <geom friction=".85 .001 .0001" solref=".016 1" solimp=".85 .95 .002" condim="3" contype="2" conaffinity="1"/>
 <joint damping=".024" armature=".00032"/>
</default>
<worldbody>
 <body name="object" pos="0 0 .044002" euler=".785398 0 0">
 <freejoint/>
 <geom type="sphere" size=".044" mass=".0456" contype="1" conaffinity="6"/>''']
    for i in range(3):
        for s in [-1,1]:
            p=[0.]*3
            p[i]=s*(.037+.001*i)
            p[(i+2)%3]=.003*s
            p[(i+1)%3]=-.009+.002*i
            q=p.copy();q[(i+1)%3]=.008+.001*s
            caps.append((p,q))
            lines.append(f'<geom type="capsule" size=".011" mass=".0024" fromto="{" ".join(map(str,p+q))}" contype="1" conaffinity="6"/>')
    lines.append('</body><geom type="box" size=".104 .104 .01" pos="0 0 -.01"/>')
    for j in range(10):
        a=2*math.pi*j/10
        lines.append(f'<body pos="{.110*math.cos(a)} {.110*math.sin(a)} .024" euler="0 0 {a}"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>')
    angles={16:[0,90,180,270],20:[185,282,334,26,78],24:[167,235,287,340,34,96]}[n]
    act=[]
    for i,deg in enumerate(angles):
        a=math.radians(deg)
        radius=.081
        bend=tilt[i] if tilt is not None else round(tangent(a,caps),6)
        lines.append(f'<body pos="{radius*math.cos(a)} {radius*math.sin(a)} .012" quat="{math.cos(a/2)*math.cos(bend/2)} {-math.sin(a/2)*math.sin(bend/2)} {math.cos(a/2)*math.sin(bend/2)} {math.sin(a/2)*math.cos(bend/2)}">')
        for j,(p,v) in enumerate([('0 0 0','0 0 .005'),('0 0 .005','-.007 0 .036'),('-.007 0 .036','-.013 0 .014'),('-.013 0 .014','-.012 0 -.008')]):
            if j:lines.append(f'<body pos="{p}">')
            axis='0 0 1' if not j else '0 1 0'
            lim=['-.27 .27','-.40 .23','-.55 .35','-.60 .38'][j]
            k=4*i+j
            lines.append(f'<joint name="j{k}" axis="{axis}" range="{lim}"/><geom type="capsule" size=".008" mass=".009" fromto="0 0 0 {v}" contype="4" conaffinity="1"/>')
            act.append(f'<position joint="j{k}" kp=".65" ctrlrange="{lim}" forcerange="-.22 .22"/>')
        lines.append('</body>'*4)
    return '\n'.join(lines+['</worldbody><actuator>',*act,'</actuator></mujoco>'])
def save(n):
    path=XML/f'hand{n}.xml'
    with path.open('x') as f:f.write(xml(n))
    return path
if __name__=='__main__':
    for n in (16,20):save(n)

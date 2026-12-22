import runtime,math,hashlib
import mujoco as mj
from runtime import XML

def xml(n):
    assert n in (16,20,24)
    lines=['''<mujoco>
<compiler angle="radian"/>
<option timestep=".005" cone="elliptic" solver="Newton" iterations="8" integrator="implicitfast"/>
<default>
 <geom friction=".85 .001 .0001" solref=".016 1" solimp=".85 .95 .002" condim="3" contype="2" conaffinity="1"/>
 <joint damping=".024" armature=".00032"/>
</default>
<worldbody>
 <body name="object" pos="0 0 .052">
 <freejoint/>
 <geom type="sphere" size=".044" mass=".0456" contype="1" conaffinity="6"/>''']
    for i in range(3):
        for s in [-1,1]:
            p=[0.]*3
            p[i]=s*(.037+.001*i)
            p[(i+2)%3]=.003*s
            p[(i+1)%3]=-.009+.002*i
            q=p.copy();q[(i+1)%3]=.008+.001*s
            lines.append(f'<geom type="capsule" size=".011" mass=".0024" fromto="{" ".join(map(str,p+q))}" contype="1" conaffinity="6"/>')
    lines.append('</body><geom type="box" size=".104 .104 .01" pos="0 0 -.01"/>')
    for j in range(10):
        a=2*math.pi*j/10
        lines.append(f'<body pos="{.110*math.cos(a)} {.110*math.sin(a)} .024" euler="0 0 {a}"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>')
    angles={16:[0,90,180,270],20:[185,282,334,26,78],24:[167,235,287,340,34,96]}[n]
    act=[]
    for i,deg in enumerate(angles):
        a=math.radians(deg)
        radius=.092 if n==16 else .091+.001*(i%3)
        lines.append(f'<body pos="{radius*math.cos(a)} {radius*math.sin(a)} .012" euler="0 0 {a}">')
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

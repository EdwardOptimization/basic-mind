import runtime,math,hashlib,itertools
import numpy as np
from runtime import XML
import mujoco as mj
objects=['Sphere','RoundedCube','CapsuleObj']
def spec(obj):
    # type, center, half sizes, capsule end or None, mass (Sphere only)
    parts=[]
    def add(g,p,s,q=None,m=None):
        parts.append((g,np.array(p),np.atleast_1d(s),None if q is None else np.array(q),m))
    if obj=='Sphere':
        add('sphere',[0]*3,.044,m=.0456)
        for i,s in itertools.product(range(3),[-1,1]):
            p=np.zeros(3);p[i]=s*.039;p[(i+1)%3]=-.008
            q=p.copy();q[(i+1)%3]=.008
            add('capsule',p,.007,q,.0024)
        return parts,.044002,.785398
    if obj=='CapsuleObj':
        for y,r,z,l,h in [(-.007,.028,0,-.022,.022),(.007,.027,-.001,-.021,.018)]:
            add('capsule',[l,y,z],r,[h,y,z])
        for a,b in itertools.product([-1,1],repeat=2):
            add('sphere',[a*.016,b*.030,0],.006)
        return parts,.028002,0.
    assert obj in ('RoundedCube','UnseenBlock')
    half=np.array([.036]*3 if obj=='RoundedCube' else [.040,.033,.027])
    r=.011 if obj=='RoundedCube' else .009
    c=half-r
    add('box',[0]*3,half-.005)
    if obj=='RoundedCube':add('sphere',[0]*3,.036)
    for i in range(3):
        for a,b in itertools.product([-1,1],repeat=2):
            p=(c-.003)*np.roll([-1,a,b],i);p[i]+= .005
            q=p.copy();q[i]*=-1
            add('capsule',p,r+.002,q)
    for a in itertools.product([-1,1],repeat=3):
        add('sphere',c*a,r)
    return parts,half[2]+.000002,0.
def tangent(a,parts,h,rot):
    # tip segment convex distance to each primitive via 1D minimisation
    ca,sa=math.cos(rot),math.sin(rot)
    def gap(b):
        def pt(x,z):
            r=.081+x*math.cos(b)+z*math.sin(b)
            z=.012-x*math.sin(b)+z*math.cos(b)-h
            y=r*math.sin(a)
            return np.array([r*math.cos(a),ca*y+sa*z,-sa*y+ca*z])
        start=pt(-.020,.055)
        v=pt(-.032,.047)-start
        def dist(g,p,s,q,m):
            d=start-p
            if g=='box':
                # piecewise quadratic, evaluate interval minima
                ts=[0.,1.]
                for u,w,l in zip(d,v,s):
                    if abs(w)>1.e-15:
                        ts.extend(t for t in ((l-u)/w,(-l-u)/w) if 0<t<1)
                ts.sort()
                for lo,hi in zip(ts[:],ts[1:]):
                    y=d+v*((lo+hi)/2)
                    active=abs(y)>s
                    w=v*active
                    if w@w>0:ts.append(min(hi,max(lo,((np.sign(y)*s-d)@w)/(w@w))))
                y=np.maximum(0,abs(d+np.outer(ts,v))-s)
                return np.linalg.norm(y,axis=1).min()
            if q is None:
                return np.linalg.norm(d+v*min(1,max(0,-(d@v)/(v@v))))-s[0]
            e=q-p
            A=v@v;B=v@e;C=e@e;D=v@d;E=e@d
            cand=[(i,min(1,max(0,(E+B*i)/C))) for i in (0,1)]+[(min(1,max(0,(B*j-D)/A)),j) for j in (0,1)]
            if A*C-B*B>1.e-20:
                i=(B*E-C*D)/(A*C-B*B);j=(E+i*B)/C
                if 0<i<1 and 0<j<1:cand.append((i,j))
            return min(np.linalg.norm(d+i*v-j*e) for i,j in cand)-s[0]
        return min(dist(*p) for p in parts)-.008
    low,high=-.62,.52
    for _ in range(32):
        b=(low+high)*.5
        if gap(b)>1.e-6:high=b
        else:low=b
    return math.ceil(high*1.e6)*1.e-6
def xml(n,obj):
    parts,h,rot=spec(obj)
    mass=.09 if obj=='UnseenBlock' else .06
    lines=['''<mujoco>
<compiler angle="radian"/>
<option timestep=".005" cone="elliptic" solver="Newton" iterations="24" integrator="implicitfast"/>
<default>
 <geom friction=".12 .001 .0001" solref=".016 1" solimp=".85 .95 .002" condim="3" contype="2" conaffinity="1"/>
 <joint damping=".024" armature=".00032"/>
</default>
<worldbody>''',f'<body name="object" pos="0 0 {h}" euler="{rot} 0 0"><freejoint/>']
    def vol(g,p,s,q,m):
        if g=='box':return 8*np.prod(s)
        return math.pi*s[0]**2*(4*s[0]/3+(0 if q is None else np.linalg.norm(q-p)))
    total=sum(vol(*t) for t in parts)
    def fmt(x):return ' '.join(map(str,x))
    for g,p,s,q,m in parts:
        loc=f'pos="{fmt(p)}"' if q is None else f'fromto="{fmt(np.r_[p,q])}"'
        weight=m or mass*vol(g,p,s,q,m)/total
        lines.append(f'<geom type="{g}" size="{fmt(s)}" mass="{weight}" {loc} contype="1" conaffinity="6"/>')
    lines.append('</body><geom type="box" size=".104 .104 .01" pos="0 0 -.01"/>')
    for j in range(10):
        a=2*math.pi*j/10
        lines.append(f'<body pos="{.110*math.cos(a)} {.110*math.sin(a)} .024" euler="0 0 {a}"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>')
    angles={16:[0,90,180,270],20:[185,282,334,26,78],24:[167,235,287,340,34,96]}[n]
    act=[]
    for i,deg in enumerate(angles):
        a=math.radians(deg)
        radius=.081
        bend=tangent(a,parts,h,rot)
        lines.append(f'<body pos="{radius*math.cos(a)} {radius*math.sin(a)} .012" quat="{math.cos(a/2)*math.cos(bend/2)} {-math.sin(a/2)*math.sin(bend/2)} {math.cos(a/2)*math.sin(bend/2)} {math.sin(a/2)*math.cos(bend/2)}">')
        for j,(p,v) in enumerate([('0 0 0','0 0 .005'),('0 0 .005','-.007 0 .036'),('-.007 0 .036','-.013 0 .014'),('-.013 0 .014','-.012 0 -.008')]):
            if j:lines.append(f'<body pos="{p}">')
            axis='0 0 1' if not j else '0 1 0'
            lim=['-.27 .27','-.40 .23','-.55 .35','-.60 .38'][j]
            k=4*i+j
            lines.append(f'<joint name="j{k}" axis="{axis}" range="{lim}"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 {v}" contype="4" conaffinity="1"/>')
            act.append(f'<position joint="j{k}" kp=".65" ctrlrange="{lim}" forcerange="-.22 .22"/>')
        lines.append('</body>'*4)
    return '\n'.join(lines+['</worldbody><actuator>',*act,'</actuator></mujoco>'])
if __name__=='__main__':
    for obj,n in itertools.product(objects,[16,20]):
        (XML/f'{obj}{n}.xml').write_text(xml(n,obj))

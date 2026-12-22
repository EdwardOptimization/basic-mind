from hands import *
from physics import model
for o,n in itertools.product(objects,(16,20)):
    m=model(n,o);d=mj.MjData(m);mj.mj_forward(m,d)
    print(o,n,m.body_inertia[1],d.ncon,[c.dist for c in d.contact])
    for t in range(3000):
        mj.mj_step(m,d)
        if t in (10,2999):print(t,d.ncon,d.nefc,d.qpos[:3],set((i-np.flatnonzero(m.geom_contype==4)[0])//4 for c in d.contact for i in c.geom if m.geom_contype[i]==4))

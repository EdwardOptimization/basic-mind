import mujoco as m,numpy as np
from protocol import bodies,schedule
for name in bodies:
 model=m.MjModel.from_xml_path('raw/'+name+'.xml')
 model.opt.disableflags |= m.mjtDisableBit.mjDSBL_ACTUATION
 d=m.MjData(model)
 up=[];ks=[]
 for a in schedule(991):
    if a[27]:m.mj_resetData(model,d)
    m.mj_step(model,d,4)
    assert not d.warning.number.any() and not d.actuator_force.any()
    up.append((1-2*sum(d.qpos[4:6]**2))>0)
    if a[29]==2:
        j=int(a[28]);ks.append(d.qvel[[0,1,5][j//2]]*(1-j%2*2))
 assert all(up) and abs(np.mean(ks))<.01
 print(name,'passive',np.mean(up),np.mean(ks),'warnings 0')

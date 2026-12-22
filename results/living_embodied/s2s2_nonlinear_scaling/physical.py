import runtime, json
import numpy as np, mujoco as mj
from warm import ge,wp,batch
from train import PGPE
def test():
    ge.init()
    result={}
    for body in ['quad','crawler']:
        e=ge.Engine(body,4)
        dna,jobs,wx,go=batch(PGPE().draw(1),195,1)[0]
        records=[]
        for a in (0.,2.5,-2.5):
            wx[:,0,63]=a
            e.reset(dna[:4],jobs[:4],wx,go)
            e.control()
            m=mj.MjModel.from_xml_path('raw/'+body+'.xml')
            n=m.nu
            expected=np.array([-1,-1,1,1,-1,-1,1,1] if n==8 else [-1,-1,1,1,0,0])
            m.actuator_gear[:,0]=np.where(a*expected<0,.25,1.)
            d=mj.MjData(m)
            mj.mj_forward(m,d)
            d.xfrc_applied[:,1]=m.body_mass*a
            ref=mj.MjModel.from_xml_path('raw/'+body+'.xml')
            ref.actuator_gear[:]=m.actuator_gear
            ref.opt.gravity[1]=a
            r=mj.MjData(ref)
            mj.mj_forward(ref,r)
            for k in range(4):
                ge.mw.step(e.m,e.d)
                mj.mj_step(m,d)
                mj.mj_step(ref,r)
                wp.synchronize()
                force=np.max(abs(d.xfrc_applied-e.d.xfrc_applied.numpy()))
                gear=np.max(abs(m.actuator_gear-e.m.actuator_gear.numpy()))
                eq=np.max(abs(d.qvel-r.qvel))
                dv=np.max(abs(e.d.qvel.numpy()-d.qvel))
                dq=np.max(abs(e.d.qpos.numpy()-d.qpos))
                records.append([a,k,force,gear,eq,dv,dq])
                assert force<1e-6 and gear==0 and eq<1e-10
        result[body]=records
        print(body,np.max(np.array(records)[:,2:],axis=0))
    runtime.Path('results/physical.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':test()

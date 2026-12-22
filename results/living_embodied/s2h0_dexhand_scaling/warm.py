import runtime
import mujoco as mj, mujoco_warp as mw,warp as wp
wp.init()
for n in [16,20]:
    c=mj.MjModel.from_xml_path(f'raw/hand{n}.xml')
    c.opt.cone=0
    m=mw.put_model(c)
    d=mw.make_data(c,nworld=1024,njmax=128,naconmax=24*1024)
    mw.reset_data(m,d)
    mw.forward(m,d)
    mw.step(m,d)
    wp.synchronize()
    print(n,d.nefc.numpy().max())

import warp as wp, mujoco as mj, mujoco_warp as mw
wp.config.quiet=True
wp.config.use_precompiled_headers=False
wp.init()
wp.set_device('cuda:0')
m=mj.MjModel.from_xml_path('raw/crawler.xml')
d=mj.MjData(m)
a=mw.put_model(m)
b=mw.put_data(m,d,nworld=4,nconmax=12,njmax=48)
for k in ['solver','cone','iterations','ls_iterations','impratio','ccd_iterations','tolerance','ls_tolerance','integrator','timestep','disableflags','enableflags','jacobian']:
 x=getattr(a.opt,k,None)
 print(k,getattr(m.opt,k),x.numpy() if hasattr(x,'numpy') else x)
for k in ['nconmax','njmax','nacon','ncon','ncollision','nworld','njmax_nnz','nefc','subtree_com','xipos','solver_niter','xfrc_applied','qacc_warmstart','time','contact']:
 x=getattr(b,k,None)
 print(k,x.shape if hasattr(x,'shape') else x if k!='contact' else vars(x).keys())
print(vars(a.opt).keys(),flush=True)
mw.reset_data(a,b)
mw.step(a,b)
wp.synchronize()
print(b.qpos.numpy(),flush=True)

import warp as wp,mujoco_warp as w,mujoco as mj,sys
sys.path.insert(0,'../l1e_lowdim_synergy_stream')
import quad_env
wp.init()
print(wp.config.kernel_cache_dir)
m=mj.MjModel.from_xml_string(quad_env.xml())
d=mj.MjData(m)
mj.mj_forward(m,d)
a=w.put_model(m); b=w.put_data(m,d,nworld=4,nconmax=12,njmax=48)
for k in ('body_mass','body_inertia','geom_friction','actuator_gear','dof_damping','body_invweight0','dof_invweight0','body_subtreemass','dof_M0','dof_Madr','actuator_acc0','dof_armature'):
 x=getattr(a,k,None);print(k,getattr(x,'shape',None),getattr(x,'dtype',None))
for k in ('qpos','qvel','xmat','xfrc_applied','ctrl','actuator_force','qfrc_actuator','nacon','nefc'):
 x=getattr(b,k,None);print(k,getattr(x,'shape',None),getattr(x,'dtype',None))
print([k for k in vars(b) if 'mat' in k or 'quat' in k])
for i in range(4):w.step(a,b)
wp.synchronize()

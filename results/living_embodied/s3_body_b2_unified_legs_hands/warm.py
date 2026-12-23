from physics import *
for name in ['quad','crawler','Sphere16','RoundedCube20']:
 print(name,flush=True)
 b=Physics(name,768)
 print(b.d.nacon.shape,b.d.nefc.shape,b.d.solver_niter.shape,b.d.overflow.shape,b.m.actuator_gear.shape,b.d.qfrc_constraint.shape,flush=True)
 b.capture()
 b.run(5)
 print(b.d.overflow.numpy().max(),flush=True)

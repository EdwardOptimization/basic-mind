"""Reject disjoint primitives before queueing them. No capacity or solver changes."""
import pathlib, inspect, linecache
import warp as wp
from mujoco_warp._src import collision_driver as cd,collision_primitive_core as pc
@wp.func
def near(a:int,b:int,x:wp.vec3,y:wp.vec3,R:wp.mat33,S:wp.mat33,h:wp.vec3,k:wp.vec3):
    u=wp.vec3(R[0,2],R[1,2],R[2,2])
    v=wp.vec3(S[0,2],S[1,2],S[2,2])
    # h,k are OBB half extents. Capsules have h.z = radius + half-length.
    if a==2 and b==3:
        d,p,f=pc.sphere_capsule(x,u,h[0],y,v,k[0],k[2]-k[0])
        return d<0.00001
    if a==3 and b==3:
        ds,ps,fs=pc.capsule_capsule(x,u,h[0],h[2]-h[0],y,v,k[0],k[2]-k[0])
        return wp.min(ds[0],ds[1])<0.00001
    if a==2 and b==6:
        db,pb,fb=pc.sphere_box(x,h[0],y,S,k)
        return db<0.00001
    if a==3 and b==6:
        dc,pp,ff=pc.capsule_box(x,u,h[0],h[2]-h[0],y,S,k)
        return wp.min(dc[0],dc[1])<0.00001
    return True
def install():
    src=inspect.getsource(cd._broadphase_filter)
    target='\n    return True\n\n  return func'
    assert src.count(target)==1
    src=src.replace(target,'''
        if type1<=type2:
          return near(type1,type2,xpos1,xpos2,xmat1,xmat2,size1,size2)
        return near(type2,type1,xpos2,xpos1,xmat2,xmat1,size2,size1)
''' +target)
    filename=str(pathlib.Path.cwd()/'.cache/tight_generated.py')
    linecache.cache[filename]=(len(src),None,src.splitlines(True),filename)
    ns=dict(vars(cd),near=near)
    exec(compile(src,filename,'exec'),ns)
    cd._broadphase_filter=ns['_broadphase_filter']
install()

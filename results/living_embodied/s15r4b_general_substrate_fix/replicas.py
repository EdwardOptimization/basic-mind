"""Same seed, same DNA at three field offsets. Isolate controller from physics."""
import runtime
import numpy as np
from warm import ge, wp, launch, gpu_data
from train import PGPE


def diagnose():
    e=ge.Engine("quad",384)
    d,b=e.d,e.brain
    f,a,c=np.indices((3,4,32)).reshape(3,-1)
    jobs=np.column_stack([f,c%4,a,np.full(len(a),180)]).astype("i")
    genes=PGPE().draw(1)[a,c%2,c]
    args=(genes,jobs,*gpu_data(1))
    e.capture(args)
    def diff(x):
        x=x.reshape(3,128,-1).astype("d")
        delta=np.abs(x[1:]-x[:1])
        assert np.isfinite(delta).all()
        return dict(max=float(delta.max()),mae=float(delta.mean()),different=int(np.any(delta,axis=-1).sum()))
    def state():
        assert np.array_equal(e.jobs.numpy(),jobs)
        z={k:diff(np.moveaxis(getattr(b,k).numpy(),-1,0)) for k in
           ("b","x","eps","cmd","ch","cen","osc","h","agc","f","syn","out","energy")}
        for k in ("c","slots","values","acc"):
            z["atlas_"+k]=diff(getattr(e.atlas,k).numpy())
        for k in ("qpos","qvel","ctrl"):
            z[k]=diff(getattr(d,k).numpy())
        assert z["eps"]["max"]==z["b"]["max"]==0
        return z
    report={"worlds":384,"pairs":256}
    e.reset(*args)
    wp.synchronize()
    for t,steps in [(50,50),(9000,8950)]:
        launch([e],"controller",steps)
        z=state()
        assert all(not v["max"] for v in z.values())
        report["controller_"+str(t)]=z
    # Inspect the first discrepant substep with the same mw.step as the tick graph.
    e.reset(*args)
    wp.synchronize()
    with wp.ScopedStream(e.stream):
        with wp.ScopedCapture() as cap:
            ge.mw.step(e.m,d)
            wp.launch(ge.upright,e.W,[d.xquat,e.atlas.slots])
        step=cap.graph
    first=None
    for tick in range(50):
        e.control()
        wp.synchronize()
        for j in range(4):
            wp.capture_launch(step,stream=e.stream)
            wp.synchronize()
            if first is not None:
                continue
            v=d.qvel.numpy()
            ids=np.flatnonzero(np.any(v!=v[np.arange(e.W)%128],axis=1))
            if ids.size:
                i=int(ids[0]); k=i%128
                ne=d.nefc.numpy()
                J=d.efc.J.numpy()
                m=int(d.nacon.numpy()[0])
                wid=d.contact.worldid.numpy()[:m]
                geom=d.contact.geom.numpy()[:m]
                addr=d.contact.efc_address.numpy()[:m,0]
                def contacts(u):
                    return sorted([(int(addr[h]),*map(int,geom[h])) for h in np.flatnonzero(wid==u)])
                def ordered(u):
                    return sorted(map(tuple,J[u,:ne[u],:14]))
                first=dict(tick=tick+1,substep=j+1,worlds=[k,i],
                    qvel=diff(v),ctrl=diff(d.ctrl.numpy()),brain_out=diff(b.out.numpy().T),
                    contacts=[contacts(k),contacts(i)],constraints=[int(ne[k]),int(ne[i])],
                    same_J=bool(np.array_equal(J[k,:ne[k],:14],J[i,:ne[i],:14])),
                    same_J_multiset=ordered(k)==ordered(i))
                assert first["ctrl"]["max"]==first["brain_out"]["max"]==0
        e.finish()
    wp.synchronize()
    report["first_physics_difference"]=first
    report["closed_50"]=state()
    launch([e],True,8950)
    report["closed_9000"]=state()
    vals,stats=e.collect(180,True)
    report["final"]={k:diff(vals[:,j]) for j,k in enumerate(("U","K","variance"))}
    report["stats"]=stats
    print("replicas",first,report["final"],flush=True)
    return report

from gpu_engine import *
from hands import objects
def test(n,obj):
    c=optimized(n,obj);c.opt.cone=0
    W=2
    m=mw.put_model(c);m.opt.warn_overflow=0
    d=mw.make_data(c,nworld=W,njmax=160,naconmax=24*W)
    tick=wp.zeros(2,dtype=int)
    err=wp.zeros((W,5),dtype=int)
    rec=wp.zeros((W,4*T,12))
    stim=wp.array(stimulus(n))
    def cycle():
        wp.launch(excite,W,[d.ctrl,stim,tick,n])
        for j in range(4):
            mw.step(m,d)
            wp.launch(monitor,W,[d.qpos,d.qvel,d.qacc,d.qfrc_actuator,d.overflow,d.nacon,d.nefc,d.solver_niter,err,n,rec,tick,j,1])
        wp.launch(advance,1,[tick])
    mw.reset_data(m,d);mw.forward(m,d);cycle()
    wp.synchronize()
    with wp.ScopedCapture() as capture:cycle()
    for _ in range(T-1):wp.capture_launch(capture.graph)
    wp.synchronize()
    log=rec.numpy()
    np.savez_compressed(f'raw/warp{obj}{n}.npz',log=log)
    out=dict(peaks=err.numpy().max(0).tolist(),ticks=int(tick.numpy()[0]),streams=stats(log))
    print(obj,n,out,flush=True)
    return out
if __name__=='__main__':
    init()
    with wp.ScopedStream(wp.Stream()):
        r={}
        for obj in objects:
            for n in (16,20):
                r[obj+str(n)]=test(n,obj)
                Path('results/gpu_gate.json').write_text(json.dumps(r,indent=1))

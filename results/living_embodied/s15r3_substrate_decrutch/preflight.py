import runtime
from pipeline import *
from warm import ge,wp
from warp_brain import Brain

def ptr(a): return ct.c_void_p(a.ctypes.data)

def parity(lib,genes):
    rng=np.random.default_rng(33157)
    stats=[]
    for arm,g in enumerate(genes):
        res=np.zeros(2)
        lib.algebra(ptr(g),arm,ptr(res))
        stats.append(dict(arm=arms[arm],odd_n=100000,odd_max=0.,zero_max=0.,mirror_axes=4,
                          mirror_max=res[0],permutations=48,perm_max=res[1],parity={}))
    for n in (6,8):
        T=600
        x=rng.normal(0,.08,(T,3*n+14)).astype('f')
        x[:,3*n]+=1
        eps=rng.standard_normal((T,n)).astype('f')
        cmd=rng.uniform(-.65,.65,(2,3)).repeat(300,0).astype('f')
        z=x[:,3*n+np.array([7,8,6])]/[.2,.2,.8]
        cmd=np.column_stack((cmd,-np.linalg.norm(z-cmd,axis=1))).astype('f')
        ref=np.zeros((4,T,n))
        ed=eps.astype('d')
        for a,g in enumerate(genes):
            lib.sequence(n,a,T,ptr(g),ptr(x),ptr(ed),ptr(cmd),ptr(ref[a]))
        b=Brain(4,n,'B')
        b.birth(np.stack(genes),np.arange(4)); b.flags.fill_(1)
        out=[]
        def cols(x):return np.repeat(x[:,None],4,1)
        for t in range(T):
            b.x.assign(cols(x[t])); b.eps.assign(cols(eps[t])); b.cmd.assign(cols(np.append(cmd[t],np.float32(1))))
            b.tick()
            out.append(b.out.numpy().copy().T)
        err=np.abs(ref-np.stack(out,1)).max((1,2))
        print('parity',n,err,flush=True)
        assert np.all(err<1e-4)
        for a in range(4):stats[a]['parity'][str(n)]=dict(ticks=T,max_abs=err[a])
    return stats

def disconnect():
    log={}
    for body,fields0 in [('quad',[0,1]),('crawler',[3])]:
        W=32
        e=ge.Engine(body,W)
        n=e.n; d=e.d
        for f in fields0:
            e.jobs.assign(np.tile(np.array([f,0,0,180],'i'),(W,1)))
            e.state.zero_();e.actuators(0)
            ge.mw.reset_data(e.m,d);ge.mw.forward(e.m,d)
            mask=[10,160,0,40][f]
            bad=np.array([(mask>>i)&1 for i in range(n)],bool)
            assert (e.state.numpy()[:,1]==mask).all()
            peak=live=0.
            for t in range(32):
                d.ctrl.fill_(.45 if t<16 else -.45)
                ge.mw.step(e.m,d)
                tau=d.qfrc_actuator.numpy()[:,6:]
                assert np.isfinite(tau).all() and not (d.overflow.numpy() & ~1536).any()
                peak=max(peak,np.abs(tau[:,bad]).max())
                live=max(live,np.abs(tau[:,~bad]).max())
            assert peak==0 and live>0
            log[fields[f]]=dict(checks=32*W*2,max_abs=float(peak),live_max=float(live))
            print(fields[f],log[fields[f]],flush=True)
    return log

def tests(genes,tag):
    ge.init()
    assert "RTX 5080" in wp.get_device().name
    return dict(start=utc(),tests=parity(compile_native(tag),genes),disconnect=disconnect(),end=utc())
def fresh():return np.random.default_rng(881).normal(0,.35,(4,60)).astype('f')
if __name__=='__main__':
    check('sources','initial')
    dump('raw/preflight.json',tests(fresh(),'pre'))

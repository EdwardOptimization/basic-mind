from gpu_engine import *
from pgpe import PGPE,pack,expand
import ctypes as ct
def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)
def fixture(n):
    # Synthetic 24-channel system has no morphology, data or physics from Hand24.
    r=np.random.default_rng(92000+n)
    x=np.zeros((500,134),'f')
    if n==24:
        x[:,:4*n+11]=r.normal(0,.2,(500,4*n+11))
    else:
        c=optimized(n);c.opt.cone=0
        m=mw.put_model(c);d=mw.make_data(c,nworld=1,njmax=160,naconmax=24)
        mw.reset_data(m,d);mw.forward(m,d)
        tick=wp.array(np.array([0,0,0,1],dtype="i"));b=Brain(1,n,'hand')
        go=wp.array(train_go());sc=wp.zeros((31,1))
        stim=stimulus(n)
        for t in range(500):
            wp.launch(sense,1,[d.qpos,d.qvel,d.qfrc_constraint,n,tick,b.x,b.out,b.eps,b.cmd,go,sc])
            x[t,:4*n+11]=b.x.numpy()[:,0]
            assert d.qfrc_constraint.numpy().dtype==np.float32
            assert np.array_equal(x[t,3*n:4*n],d.qfrc_constraint.numpy()[0,6:])
            d.ctrl.assign(stim[t,:1]);b.out.assign((stim[t,:1]/.32).T.copy())
            for _ in range(4):mw.step(m,d)
            wp.launch(advance,1,[tick])
        assert not x[0,3*n:4*n].any() and np.count_nonzero(x[:,3*n:4*n])>500
    x[:,107:107+n]=r.normal(size=(500,n))
    x[:,131:]=train_go()[np.arange(500)*12]
    return x
def check(dna,stage,fixed=None):
    lib=ct.CDLL(str(runtime.ROOT/'tmp/gates.so'))
    lib.silent.restype=ct.c_double
    res=[]
    raw=dict(dna=dna)
    for n in (16,20,24):
        rng=np.random.default_rng(n+93000)
        x=fixture(n) if fixed is None else fixed["x"+str(n)].copy()
        raw['x'+str(n)]=x
        ps=[(np.arange(n),np.arange(8))]+[(rng.permutation(n),rng.permutation(8)) for _ in range(48)]
        data=[]
        for p,q in ps:
            y=x.copy()
            for k in range(4):y[:,k*n:k*n+n]=x[:,k*n+p]
            y[:,107:107+n]=x[:,107+p]
            y[:,4*n+3:4*n+11]=x[:,4*n+3+q]
            data.append(y)
        data=np.array(data,dtype='d')
        cpu=[]
        for a in range(4):
            def run(u,audit=0):
                out=np.zeros((500,32))
                lib.trace(n,a,audit,ptr(dna[a]),ptr(u),ptr(out),16)
                assert np.isfinite(out).all()
                return out
            base=run(data[0],1)
            cpu.append(base)
            perm=max(abs(run(y)[:,:n]-base[:,p]).max() for (p,_),y in zip(ps[1:],data[1:]))
            scale=[]
            for s in [.1,10]:
                y=data[0].copy();y[:,4*n:4*n+3]*=s;y[:,131:]*=s
                o=run(y)
                for sl in [slice(25,26),slice(26,29),slice(29,32)]:
                    scale.append(np.linalg.norm(o[:,sl]-base[:,sl])/np.linalg.norm(base[:,sl]))
            sums=[lib.silent(a,ptr(dna[a]),k) for k in (4,8,16,32)]
            res.append(dict(arm='ABCD'[a],n=n,perm=perm,scale=max(scale),remodel=sums,spread=np.ptp(sums),load_nonzero=int(np.count_nonzero(x[:,3*n:4*n]))))
        raw['cpu'+str(n)]=cpu
        count=len(ps)+2;W=count*4
        arms=np.repeat(np.arange(4),count)
        b=Brain(W,n,'hand');b.birth(dna[arms],arms);b.flags.fill_(1)
        inp=np.tile(np.concatenate([data,data[:1],data[:1]]),(4,1,1)).astype('f').transpose(1,2,0).copy()
        cmd=np.zeros((5,W),'f');cmd[3]=np.tile([0]*49+[1000,-1000],4)
        out=[]
        for t,d in enumerate(inp):
            cmd[:3]=d[131:];b.cmd.assign(cmd)
            b.x.assign(d[:4*n+11]);b.eps.assign(d[107:107+n]);b.tick()
            out.append(b.out.numpy().T.copy().reshape(4,count,n))
            for key in ['out','cost','work','ch','cen','osc','h','syn','agc','f','f_slow','energy','b']:
                v=getattr(b,key).numpy().reshape(-1,4,count)
                assert np.isfinite(v).all() and (v[:,:,-2:]==v[:,:,:1]).all(),key
        out=np.array(out).transpose(1,0,2,3)
        raw['gpu'+str(n)]=out[:,:,0]
        for a in range(4):
            perm=max(abs(out[a,:,j,:]-out[a,:,0,:][:,p]).max() for j,(p,_) in enumerate(ps))
            res[-4+a].update(gpu_perm=float(perm),max_action=float(abs(out[a,:,0]-cpu[a][:,:n]).max()),v_all_state=0)
            print(res[-4+a],flush=True)
    np.savez_compressed(f'raw/{stage}.npz',**raw)
    Path(f'results/{stage}.json').write_text(json.dumps(res,indent=2))
    assert all(r['perm']==r['gpu_perm']==0 and r['max_action']<(1e-12 if 'fp64' in stage else 1e-5) and r['scale']<.01 and r['spread']<1e-10 for r in res)
def both(dna,champ=False):
    global Brain
    import precision,warp_reference,warp_brain
    assert precision.generate()==Path("warp_reference.py").read_text()
    tag="champion_math" if champ else "math"
    Brain=warp_brain.Brain
    check(dna,tag,np.load("raw/math.npz") if champ else None)
    Brain=warp_reference.Brain
    check(dna,"fp64_"+tag,np.load("raw/math.npz"))
    Brain=warp_brain.Brain
if __name__=="__main__":
    init();both(expand(pack(PGPE().mean[:,0])))

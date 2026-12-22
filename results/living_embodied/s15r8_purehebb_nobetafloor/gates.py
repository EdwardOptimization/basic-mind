import runtime
from pathlib import Path
import numpy as np, ctypes as ct, subprocess, json
from warm import ge, wp
from pipeline import dump, check, utc, blindgenes, digest
from warp_brain import Brain


def torque():
    results = {}
    for m, fields in [("quad", [0, 1]), ("crawler", [3])]:
        n = 8 if m == "quad" else 6
        W = 32
        e = ge.Engine(m, W)
        jobs = np.zeros((W, 4), "i")
        jobs[:, 0] = np.resize(fields, W)
        e.reset(
            np.zeros((W, 72), "f"),
            jobs,
            np.zeros((4, 9000, 65), "f"),
            np.zeros((4, 30, 3), "f"),
        )
        e.actuators(0)
        e.d.ctrl.fill_(0.5)
        active = peak = 0.0
        mask = np.array([10, 160, 0, 40])[jobs[:, 0]]
        bad = (mask[:, None] >> np.arange(n) & 1).astype(bool)
        for _ in range(16):
            ge.mw.step(e.m, e.d)
            x = abs(e.d.qfrc_actuator.numpy()[:, 6:])
            peak = max(peak, float(x[bad].max()))
            active = max(active, float(x[~bad].max()))
        assert peak == 0 and active > 0 and np.isfinite(x).all()
        results[m] = [peak, active, int(bad.sum() * 16)]
    return results


def gates(champ=False):
    check("training")
    check("initial", "sources")
    if champ:
        check("training", "frozen")
    subprocess.run(["bash", "build.sh", "tests", "test"], check=True)
    lib = ct.CDLL(str(runtime.ROOT / "tmp/test.so"))
    ge.init()
    assert "RTX 5080" in wp.get_device().name
    rng = np.random.default_rng(71234)
    opened, scaled, perms, noise = [np.random.default_rng(k) for k in range(71235,71239)]
    genes = blindgenes()[:, 0] if champ else rng.normal(0, 0.45, (4, 72)).astype("f")

    def ptr(v):
        return ct.c_void_p(v.ctypes.data)

    T = 256
    report = dict(utc=utc(), champions=champ, torque=torque(), arms={})
    report["fixtures"] = {}
    for a,size in enumerate((70,70,70,70)):
        genes[a,size:]=0
    report["ticks"]=T
    for a in range(4):
        lib.tiecheck(a,ptr(genes[a]))
        lib.checkmath(a, ptr(genes[a]))
        report["arms"]["ABCD"[a]] = dict(
            odd_trials=100000,
            odd=0,
            zero=0,
            y0=0,
            permutations=0,
            perm_error=0,
            parity=0, atp_parity=0, max_mass_error=0, min_prob=1., gpu_account_error=0., gpu_softmax_error=0., scale={}, first_tick_scale={},first_tick_relative={},after_first={},joint={},
            imu_permutations=0,imu_error=0, v_injection=0,
            gpu_v_injection=0,
            min_sum_p2=1.,min_p_max=1.,reference_max=0.,original_r7_max=0.,zero_stream_max=0.,active={},parity_by_width={}, inactive_max=0, readonly_drift=0,
        )
    for n in (6, 8, 12):
        d = opened.normal(size=(T, 68)).astype("f").astype("d")
        d[:, :50] = (d[:, :50] * 0.2).astype("f")
        d[:, 62:65] = (d[:, 62:65] * 0.25).astype("f")
        d[:, 65] = -abs(d[:, 65])
        d[:, 66:] = 1
        d[-32:, 67] = 0
        d[-16:, 66] = 0
        d[32:66,62] += 3.5
        d[66:120,62] -= 3.5
        d[120:168,63] += 3.5
        d[168:210,62] += 3.5
        d[210:,62] -= 3.5
        report["fixtures"][str(n)] = digest(d)
        ids = 3*n+np.r_[1,2,4:10]
        sensor = np.zeros((30000,68))
        sensor[:,np.r_[ids,n:2*n,62:65]] = (.2*scaled.normal(size=(30000,11+n))).astype("f")
        report["fixtures"]["scale"+str(n)] = digest(sensor)
        counts=[]
        ref = []
        routes=[]
        for a, info in enumerate(report["arms"].values()):

            def run(x,labels=None):
                x=x.copy()
                x[:,62:65]=(x[:,62:65]*[.2,.2,.8]).astype("f")
                o = np.zeros((T, 52))
                lib.tracebrain(a, n, T, ptr(genes[a]), ptr(x), ptr(o),None if labels is None else ptr(labels))
                assert np.isfinite(o).all()
                return o

            base = run(d)
            routes.append(base[:,16:32])
            err=np.zeros(3)
            stream=d.copy()
            stream[:,62:65]=(stream[:,62:65]*[.2,.2,.8]).astype('f')
            lib.reference(a,n,T,ptr(genes[a]),ptr(stream),ptr(err))
            for key,diff in zip(('reference_max','original_r7_max','zero_stream_max'),err):
                info[key]=max(info[key],float(diff))
            ref.append(base)
            counts.append(base[:,13])
            assert np.all(base[:,13]==8)
            info["active"][str(n)]=base[:,13].astype(int).tolist()
            m = d.copy()
            m[:, 3 * n] *= -1
            assert np.array_equal(run(m), base)
            for _ in range(16):
                p = perms.permutation(n)
                m = d.copy()
                for j in [0, n, 2 * n, 50]:
                    m[:, j : j + n] = d[:, p + j]
                diff = abs(run(m)[:, :n] - base[:, p]).max()
                info["permutations"] += 1
                info["perm_error"] = max(info["perm_error"], float(diff))
                assert diff < 1e-12
            for _ in range(16):
                perm=noise.permutation(8)
                m=d.copy()
                m[:,ids]=d[:,ids[perm]]
                labels=(ids[np.argsort(perm)[[5,6,4]]]-3*n).astype("i")
                err=float(abs(run(m,labels)[:,:n]-base[:,:n]).max())
                assert err < 1e-12,(a,n,err)
                info["imu_permutations"]+=1
                info["imu_error"]=max(info["imu_error"],err)
            groups={}
            groups.update(imu=slice(8),dq=slice(8,8+n))
            groups.update(self=slice(20,23),target=slice(23,26),E=slice(26,27))
            def measure(factor):
                x=(sensor*factor).astype('f').astype('d')
                o=np.zeros((len(x),27))
                lib.features(a,n,len(x),ptr(genes[a]),ptr(x),ptr(o))
                return o
            baseline=measure(1.)
            for factor in [.1,10.]:
                z=measure(factor)
                for group,j in groups.items():
                    key=f"{n}_{group}_{factor}"
                    ratio=float(np.linalg.norm(z[:,j]-baseline[:,j])/np.linalg.norm(baseline[:,j]))
                    info["scale"][key]=ratio
                    info["first_tick_scale"][key]=float(np.linalg.norm(z[0,j]-baseline[0,j]))
                    info["after_first"][key]=float(np.linalg.norm(z[1:,j]-baseline[1:,j])/np.linalg.norm(baseline[1:,j]))
                    norm0=float(np.linalg.norm(baseline[0,j]))
                    info["first_tick_relative"][key]=info["first_tick_scale"][key]/norm0 if norm0 else None
                    assert info["after_first"][key]<.02,(key,info["after_first"][key])
                    info['joint'][f"{n}_{factor}"]=float(np.linalg.norm(z[:,20:26]-baseline[:,20:26])/np.linalg.norm(baseline[:,20:26]))
        b = Brain(12, n, "B")
        idx=np.tile(np.arange(4),3)
        b.birth(genes[idx],idx)
        assert not b.syn.numpy().any() and not b.osc.numpy()[:, :2].any()
        assert not b.osc.numpy()[:,4:].any() and not b.cen.numpy()[:,3:].any()
        assert not b.h.numpy()[7:].any()
        acts, costs = [], []
        for t,row in enumerate(d):
            for arr, v in [
                (b.x, row[: 3 * n + 14]),
                (b.cmd, row[62:67]),
                (b.eps, row[50 : 50 + n]),
                (b.flags, row[66:]),
            ]:
                inp=np.repeat(v[:,None],12,axis=1).astype("i" if arr is b.flags else "f")
                if arr is b.cmd:
                    inp[:3,:]=(v[:3]*[.2,.2,.8]).astype("f")[:,None]
                    inp[3,4:8]+=1000
                    inp[3,8:]-=1000
                arr.assign(inp)
            oldsyn,oldcen,oldosc=[x.numpy().copy() for x in (b.syn,b.cen,b.osc)]
            oldema=b.ch.numpy()[7].copy()
            b.tick()
            for state in (b.syn,b.cen,b.osc,b.h,b.ch,b.agc,b.f,b.out,b.energy,b.work,b.cost):
                raw=state.numpy()
                for off in (4,8): assert np.array_equal(raw[...,:4],raw[...,off:off+4])
            stats=b.h.numpy()
            assert np.array_equal(stats[7,:4],np.asarray(counts)[:,t])
            osc,cen,syn,feat=b.osc.numpy(),b.cen.numpy(),b.syn.numpy(),b.f.numpy()
            acts_gpu=b.out.numpy().astype(float)
            mix=(.5+.5*np.tanh(b.b.numpy()[38].astype(float)+b.b.numpy()[39]*b.ch.numpy()[4].astype(float)+b.b.numpy()[40]*stats[3].astype(float)))
            sigma=np.where(idx>=2,.215*mix,.012+.203*mix)
            sigma2=sigma**2 if row[66] else np.zeros_like(acts_gpu)
            energy=np.sqrt(osc[:,3,:].astype(float)*np.square(osc[:,:2,:].astype(float)).sum(1)+1e-8).mean(0)
            energy+=150*np.abs(syn[0].astype(float)-oldsyn[0]).mean((0,1))+4*(sigma2+.05*acts_gpu**2).mean(0)
            residual=abs(energy-b.cost.numpy()[0])
            assert residual.max()<1e-5
            for a,info in enumerate(report["arms"].values()):
                info["gpu_account_error"]=max(info["gpu_account_error"],float(residual[a]))
                k=int(stats[7,a])
                p=osc[:k,3,a].astype(float)
                assert np.isfinite(p).all() and np.all(p>=0) and abs(p.sum()-1)<1e-6
                info['max_mass_error']=max(info['max_mass_error'],float(abs(p.sum()-1)))
                info['min_prob']=min(info['min_prob'],float(p[p>0].min()))
                if a>=2:
                    assert np.array_equal(osc[:,2,a],oldosc[:,2,a])
                assert (p>0).all()
                agc=b.agc.numpy()[:,:,a].astype(float)
                goal=(b.cmd.numpy()[:3,a]-agc[0,-3:])/(np.sqrt(agc[1,-3:])+1e-5)
                field=np.r_[.45*np.sign(goal)*np.log1p(abs(goal)),feat[16:24,a]]
                logits=-oldosc[:,2,a]*np.square(oldcen[:,:11,a]-field).sum(1)
                weights=np.exp(logits-logits.max())
                err=float(abs(weights/weights.sum()-p).max())
                info['gpu_softmax_error']=max(info['gpu_softmax_error'],err)
                assert err<1e-5
                info['min_sum_p2']=min(info['min_sum_p2'],float(p@p))
                info['min_p_max']=min(info['min_p_max'],float(p.max()))
                post=acts_gpu[:,a]-oldema[:,a]
                ema=b.ch.numpy()[7,:,a]
                if row[66]:
                    np.testing.assert_allclose(ema,oldema[:,a]+b.b.numpy()[65,a]*post,atol=2e-7)
                else: assert np.array_equal(ema,oldema[:,a])
                if row[67]:
                    pre=np.broadcast_to(feat[:,a],(n,25)).copy()
                    pre[:,24]=b.ch.numpy()[6,:,a]
                    z=post if a%2 else sigma[:,a]*b.ch.numpy()[5,:,a]
                    np.testing.assert_allclose(syn[4,:,:,a],pre*z[:,None],atol=2e-7)
                    np.testing.assert_allclose(syn[3,:,:,a],b.b.numpy()[64,a]*oldsyn[3,:,:,a]+oldsyn[4,:,:,a],rtol=2e-6,atol=1e-7)
                else:
                    assert np.array_equal(syn[:,:,:,a],oldsyn[:,:,:,a])
                    assert np.array_equal(osc[:,4:,a],oldosc[:,4:,a])
            fixed=(b.ch.numpy()[7],stats[[0,1]],cen,osc[:,2],osc[:,4:],syn,b.agc.numpy())
            if t==T-17: frozen=[v.copy() for v in fixed]
            if t>=T-16:
                assert all(np.array_equal(x,y) for x,y in zip(frozen,fixed))
            costs.append(b.cost.numpy()[0].copy())
            acts.append(b.out.numpy().T.copy())
        for a, info in enumerate(report["arms"].values()):
            diff = float(abs(np.asarray(acts)[:, a] - ref[a][:,:n]).max())
            err=float(abs(np.asarray(costs)[:,a]-ref[a][:,15]).max())
            print("parity",n,a,diff,err,flush=True)
            info["atp_parity"]=max(info["atp_parity"],err)
            assert err<1e-5
            assert diff < 1e-4
            info["parity_by_width"][str(n)]=diff
            info["parity"] = max(info["parity"], diff)
    assert report["arms"]["A"]["original_r7_max"]==0
    return report


if __name__ == "__main__":
    import sys

    name = sys.argv[1]
    assert name in ("pre","champion")
    report = gates(name == "champion")
    if name=="champion":
        pre=json.loads(Path("raw/pre.json").read_text())
        assert pre['fixtures']==report['fixtures']
    dump("raw/" + name + ".json",report)
    if name=="champion":
        from pipeline import seal
        seal("champion",["raw/champion.json","frozen.sha256","LOCK.md","training.sha256"])
        check("champion")

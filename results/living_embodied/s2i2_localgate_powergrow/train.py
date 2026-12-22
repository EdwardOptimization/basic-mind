import runtime
import numpy as np, json, time, csv, subprocess
from pathlib import Path
from datetime import datetime, timezone


def utc():
    return datetime.now(timezone.utc).isoformat()


def ranks(y):
    _, j, n = np.unique(y, return_inverse=True, return_counts=True)
    return (np.cumsum(n)[j] - (n[j] + 1) / 2) / 255 - 0.5


class PGPE:
    def __init__(self):
        self.rng = [np.random.Generator(np.random.PCG64(60000 + r)) for r in range(2)]
        self.extra = [np.random.default_rng(61000+r) for r in range(2)]
        self.mean = np.zeros((4, 2, 72))
        for r, rng in enumerate(self.rng):
            core = rng.normal(0, .35, 60)
            self.mean[:,r,:56] = core[np.r_[0:52,56:60]]
            q, upper = np.linalg.qr(np.eye(2)+rng.normal(0,.6,(2,2)))
            q *= np.sign(np.diag(upper))
            if np.linalg.det(q)<0: q[:,1] *= -1
            win = np.clip(rng.normal(0,.30,(2,3)), -.85, .85)
            self.mean[:,r,56:60] = 2*np.arctanh(1.25*q.ravel()/2)
            self.mean[:,r,60:66] = 2*np.arctanh(win.ravel())
            self.mean[:,r,66:68] = .50
            rng.normal(0,.35)  # preserve R5b draw order
            extra=self.extra[r].normal(0,.35,3)
            self.mean[:,r,68:70]=extra[:2]
            self.mean[2:,r,70]=extra[2]
        self.m = self.mean * 0
        self.v = self.mean * 0
        self.best = np.full((4, 2), -np.inf)
        self.origin = np.zeros((4, 2, 2), int)
        self.panel = np.zeros((4, 2, 4, 72), "f")

    def draw(self, g):
        z = np.stack([r.normal(size=(128, 73)) for r in self.rng])
        z = np.concatenate([z, -z], axis=1)
        self.z = np.zeros((4, 2, 256, 72))
        self.z[..., :68] = z[:, :, np.r_[0:52,56:72]]
        ex = np.stack([r.normal(size=(128,3)) for r in self.extra])
        self.z[:,:,:,68:70] = np.concatenate([ex,-ex],axis=1)[...,:2]
        self.z[2:,:,:,70] = np.concatenate([ex,-ex],axis=1)[...,2]
        self.sigma = 0.35 - 0.25 * (g - 1) / 74
        self.dna = (self.mean[:, :, None] + self.sigma * self.z).astype("f")
        return self.dna

    def update(self, g, scores):
        grad = np.zeros_like(self.mean)
        for a, r in np.ndindex(4, 2):
            y = scores[a, r]
            i = y.argmax()
            grad[a, r] = ranks(y) @ self.z[a, r] / 256
            if g >= 46 and y[i] > self.best[a, r]:
                self.panel[a, r, 3] = self.dna[a, r, i]
                self.best[a, r] = y[i]
                self.origin[a, r] = g, i
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad**2
        self.mean += (
            0.08 * self.m / (1 - 0.9**g) / (np.sqrt(self.v / (1 - 0.999**g)) + 1e-8)
        )
        if g in [55, 65, 75]:
            self.panel[:, :, g // 10 - 5] = self.mean


def sentinel(eng,args):
    from gpu_engine import wp, mw, inspect_step
    checks=[]
    for e,arg in zip(eng,args):
        e.reset(*arg)
        e.control()
        e.actuators(0)
        e.d.ctrl.assign(e.brain.out.numpy().T.copy())
        d=e.d
        for _ in range(4):
            mw.step(e.m,d)
            wp.launch(inspect_step,e.W,[e.n,e.state,e.errors,d.nacon,d.nefc,d.overflow,d.qfrc_actuator,d.xquat,1])
        err=e.errors.numpy()
        assert not err[:,[2,4]].any()
        assert (err[:,3]==8*(arg[1][:,0]!=2)).all()
        checks.append(int(err[:,3].sum()))
    return checks


def main():
    from warm import construct, launch, batch, wp, ge

    assert not Path("raw/evolution.npz").exists()
    assert json.loads(Path("raw/pre.json").read_text())["passed"]
    for f in ["sources", "initial", "training", "demos", "pre"]:
        subprocess.run(["sha256sum", "-c", f + ".sha256"], check=True)
    pg = PGPE()
    np.save("raw/gen0.npy",pg.mean)
    log = dict(start=utc(), gens=[])
    clock = time.perf_counter
    t = clock()
    ge.init()
    log["device"] = wp.get_device().name
    assert "RTX 5080" in log["device"]
    dna = pg.draw(1)
    args = batch(dna, 180, 1)
    eng = construct(args)
    log["init_s"] = clock() - t
    for e, a in zip(eng, args):
        e.reset(*a)
    wp.synchronize()
    launch(eng, "controller", 20)
    t = clock()
    launch(eng, "controller", 500)
    log["control_s_tick"] = (clock() - t) / 500
    print("prepared", log, flush=True)

    def run(dna, L, g):
        start = utc()
        t = clock()
        args = batch(dna, L, g)
        checks=sentinel(eng,args) if g in (1,75) else []
        for e, a in zip(eng, args):
            e.reset(*a)
        wp.synchronize()
        sim = clock()
        audit = g in [1, 75]
        launch(eng, audit, L * 50)
        done = clock()
        (q, qa), (c, ca) = [e.collect(L, audit) for e in eng]
        assert all(np.isfinite(e.brain.agc.numpy()).all() and not e.brain.h.numpy()[9].any() for e in eng)
        atp=np.concatenate([e.brain.cost.numpy()[1]/(L*50) for e in eng])
        assert np.isfinite(atp).all() and (atp>=.70).all()
        vals = np.column_stack([np.concatenate([q,c]),atp]).reshape(4,4,2,256,2,4)
        dt = clock() - t
        return vals, dict(
            gen=g, torque_checks=checks,
            L=L,
            utc=start,
            seconds=dt,
            sim_s=done - sim,
            Msteps_s=16384 * L * 200 / (done - sim) / 1e6,
            control_fraction=log["control_s_tick"] * L * 50 / (done - sim),
            quad=qa,
            crawler=ca,
        )

    start = clock()
    L = 180
    log["L"] = L
    vals, info = run(dna, L, 1)
    history = []
    means = []
    with open("results/evolution.csv", "x") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "gen",
                "arm",
                "rep",
                "L",
                "search_sigma",
                "mean_sigma",
                "champion_sigma",
                "champion_draw",
                "mean",
                "best",
                "U",
                "K",
                "ATP", "ATP_active","K_per_ATP",
                "seconds",
                "Msteps_s",
            ]
        )
        for g in range(1, 76):
            if g > 1:
                vals, info = run(pg.draw(g), L, g)
            hist = vals.astype("f")
            history.append(hist)
            u,k,_,atp=np.moveaxis(hist.astype("d"),-1,0)
            scores=(2*u+2*k).mean((0,4))
            pg.update(g, scores)
            means.append(pg.mean.copy())
            for a, r in np.ndindex(4, 2):
                y = scores[a, r]
                wr.writerow(
                    [
                        g,
                        "ABCD"[a],
                        r,
                        L,
                        pg.sigma,
                        np.sqrt(hist[:, a, r, :, :, 2].astype("d").mean()),
                        np.sqrt(hist[:, a, r, y.argmax(), :, 2].astype("d").mean()),
                        y.argmax(),
                        y.mean(),
                        y.max(),
                        *hist[:, a, r, ..., :2].astype("d").mean((0, 1, 2)),
                        hist[:,a,r,...,3].astype("d").mean(),
                        (atp[:,a,r]-.70).mean(), (k[:,a,r]/atp[:,a,r]).mean(),
                        info["seconds"],
                        info["Msteps_s"],
                    ]
                )
            f.flush()
            log["gens"].append(info)
            log["evolution_s"] = clock() - start
            log["finish"] = utc()
            Path("raw/timing.json").write_text(json.dumps(log, indent=2))
            print(
                "generation",
                g,
                info["seconds"],
                info["Msteps_s"],
                log["evolution_s"],
                flush=True,
            )
    np.savez_compressed(
        "raw/evolution.npz",
        hist=np.array(history),
        means=np.array(means),
        candidates=pg.panel,
        origin=pg.origin,
    )


if __name__ == "__main__":
    main()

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
        self.rng = [np.random.default_rng(60000 + r) for r in range(2)]
        self.mean = np.tile([r.normal(0, 0.35, 63) for r in self.rng], (4, 1, 1))
        self.m = self.mean * 0
        self.v = self.mean * 0
        self.best = np.full((4, 2), -np.inf)
        self.origin = np.zeros((4, 2, 2), int)
        self.panel = np.zeros((4, 2, 4, 63), "f")

    def draw(self, g):
        z = np.stack([r.normal(size=(128, 63)) for r in self.rng])
        self.z = np.concatenate([z, -z], axis=1)
        self.sigma = 0.35 - 0.25 * (g - 1) / 59
        self.dna = (self.mean[:, :, None] + self.sigma * self.z).astype("f")
        self.dna[::2, :, :, 61:] = 0
        return self.dna

    def update(self, g, scores):
        grad = np.zeros_like(self.mean)
        for a, r in np.ndindex(4, 2):
            y = scores[a, r]
            i = y.argmax()
            grad[a, r] = ranks(y) @ self.z[r] / 256
            if g >= 31 and y[i] > self.best[a, r]:
                self.panel[a, r, 3] = self.dna[a, r, i]
                self.best[a, r] = y[i]
                self.origin[a, r] = g, i
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad**2
        self.mean += (
            0.08 * self.m / (1 - 0.9**g) / (np.sqrt(self.v / (1 - 0.999**g)) + 1e-8)
        )
        self.mean[::2, :, 61:] = 0
        if g in [40, 50, 60]:
            self.panel[:, :, g // 10 - 4] = self.mean


def length(t):
    return (
        240
        if t * 60 <= 1440
        else min(240, max(180, round(240 * 1260 / (60 * t) / 6) * 6))
    )


def main():
    from warm import construct, launch, batch, wp, ge

    assert not Path("raw/evolution.npz").exists()
    for f in ["sources", "initial", "training"]:
        subprocess.run(["sha256sum", "-c", f + ".sha256"], check=True)
    pg = PGPE()
    log = dict(start=utc(), gens=[])
    clock = time.perf_counter
    t = clock()
    ge.init()
    log["device"] = wp.get_device().name
    assert "RTX 5080" in log["device"]
    dna = pg.draw(1)
    args = batch(dna, 240, 1)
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
        for e, a in zip(eng, args):
            e.reset(*a)
        wp.synchronize()
        sim = clock()
        audit = g in [1, 60]
        launch(eng, audit, L * 50)
        done = clock()
        (q, qa), (c, ca) = [e.collect(L, audit) for e in eng]
        vals = np.concatenate([q, c]).reshape(4, 4, 2, 256, 2, 2)
        dt = clock() - t
        return vals, dict(
            gen=g,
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
    vals, info = run(dna, 240, 1)
    L = length(info["seconds"])
    log["pilot"] = info
    log["L"] = L
    print("pilot", info, L, flush=True)
    if L != 240:
        log["extra_pilot_s"] = clock() - start
        start = clock()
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
                "sigma",
                "mean",
                "best",
                "U",
                "K",
                "seconds",
                "Msteps_s",
            ]
        )
        for g in range(1, 61):
            if g > 1:
                vals, info = run(pg.draw(g), L, g)
            hist = vals.astype("f")
            history.append(hist)
            scores = 2 * hist.astype("d").sum(-1).mean((0, 4))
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
                        y.mean(),
                        y.max(),
                        *vals[:, a, r].mean((0, 1, 2)),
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

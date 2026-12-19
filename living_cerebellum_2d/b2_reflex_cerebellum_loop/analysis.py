from run_b2 import *
import pandas as pd
from scipy.stats import t as student

metrics = ["mse", "fire", "vx", "distance", "current", "angle", "severity"]
keys = ["task", "suite", "arm"]
root = Path("results")


def aggregate():
    rows = []
    curves = []
    peak = 0
    live = []
    ng = 0
    for seed, suite, n, world in cases():
        with np.load(f"raw/{seed}_{suite}_{n}.npz") as z:
            assert z["world"] == world and z["lock"] == sha("frozen.json")
            assert z["grad"] == 240 and not any(
                z[k] for k in ("backward", "mpc_grad", "param_grad")
            )
            ng += int(z["grad"])
            peak = max(peak, int(z["peak"]))
            tr = z["freeze"]
            x = z["metrics"].astype(float)
        assert (
            x.shape == (240, 17, 32, 6)
            and np.isfinite(x).all()
            and np.isfinite(tr).all()
        )
        assert np.array_equal(x[:120, 4:6], x[:120, 6:8])
        assert not tr[:120].any() and not tr[120:, :2].any() and tr[-1, 2] > 0
        live.append(float(tr[-1, 2]))
        y = x.mean(2)
        y[:, :, 4:] *= 0.02
        y = np.concatenate([y, y[:, :, 4:].sum(2, keepdims=True)], 2)
        w = y[180:] if suite in faults else y
        v = w.sum(0)
        v[:, :3] /= len(w)
        for j in range(17):
            k = [tasks[j % 2], suite, arms[j // 2]]
            rows.append([*k, seed, n, *v[j]])
            curves.append(
                pd.DataFrame(y[:, j], columns=metrics).assign(
                    task=k[0], suite=suite, arm=k[2], step=np.arange(240)
                )
            )
    assert peak < 2400000000 and ng == 19200
    per_n = pd.DataFrame(rows, columns=keys + ["seed", "n"] + metrics)
    curves = pd.concat(curves).groupby(keys + ["step"], as_index=False)[metrics].mean()
    ps = per_n.groupby(keys + ["seed"], as_index=False)[metrics].mean()
    summary = ps.groupby(keys)[metrics].mean()
    half = ps.groupby(keys)[metrics].sem() * student.ppf(0.975, 4)
    tables = dict(
        per_size=per_n,
        curves=curves,
        per_seed=ps,
        summary=summary.join(summary - half, rsuffix="_lo")
        .join(summary + half, rsuffix="_hi")
        .reset_index(),
        contrasts=contrasts(ps),
    )
    audit = dict(
        episodes=len(live),
        action_grad_calls=ng,
        backward=0,
        mpc_grad=0,
        param_grad=0,
        nonfinite=0,
        peak_reserved_bytes=peak,
        pre_fault_delta=0,
        frozen_delta=0,
        live_min_max_change=min(live),
        weights={
            str(p): sha(check(p)) for p in sorted((B1 / "raw").glob("3[1-5]_NoZ.pt"))
        },
        tf32=t.backends.cuda.matmul.allow_tf32,
        deterministic=t.are_deterministic_algorithms_enabled(),
    )
    return tables, audit


def contrasts(ps):
    out = []
    d = ps.set_index(keys + ["seed"]).sort_index()

    def add(a, b, m, factor=1):
        x = (
            factor * d.loc[(task, suite, b), m] - d.loc[(task, suite, a), m]
        ).to_numpy()
        if m == "distance":
            x = -x
        mu = x.mean()
        se = x.std(ddof=1) / np.sqrt(5)
        h = student.ppf(0.975, 4) * se
        p = 2 * student.sf(abs(mu / se), 4) if se else float(mu == 0)
        out.append([task, suite, a, b, m, factor, mu, mu - h, mu + h, p])

    pure = "Pure-Reflex"
    online = "Online-RLS"
    for task in tasks:
        for suite in suites:
            if task == tasks[0] and suite not in faults:
                add(pure, "NoReflex-PD", "severity")
            for a in ["Logit", "Mod"]:
                if suite in faults:
                    for b in ["Frozen-Mod", "NoZ-MPC", "Prior-RLS"]:
                        for m in metrics[:2]:
                            add(a, b, m)
                elif task == tasks[0]:
                    for b in [pure, online]:
                        add(a, b, "mse")
                    add(a, pure, "fire", 0.6)
                else:
                    for b in [pure, online, "NoZ-1StepGrad"]:
                        for m in ["mse", "distance", "fire"]:
                            add(a, b, m)
    z = pd.DataFrame(
        out, columns=keys + ["baseline", "metric", "factor", "benefit", "lo", "hi", "p"]
    )
    idx = z.p.argsort().to_numpy()
    z.loc[idx, "holm"] = np.minimum(
        1, np.maximum.accumulate(z.p.to_numpy()[idx] * np.arange(len(z), 0, -1))
    )
    z["win"] = (z.holm < 0.05) & (z.benefit > 0)
    return z


if __name__ == "__main__":
    tables, audit = aggregate()
    audit["open_loop_max_abs"] = equivalence()
    for k, v in tables.items():
        v.to_csv(root / (k + ".csv"), index=False)
    (root / "audit.json").write_text(json.dumps(audit, indent=2))

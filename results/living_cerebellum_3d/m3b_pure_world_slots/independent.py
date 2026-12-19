"""Re-evaluate endpoints from raw traces without analysis.py."""

import numpy as np, pandas as pd, json
from pathlib import Path
from scipy import stats


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-10, atol=1e-13, equal_nan=True)


def verify_tables():
    def load(f):
        return pd.read_csv(f"results/{f}.csv", float_precision="round_trip")

    ps = load("per_seed")
    gr = load("slot_growth")
    sm = load("summary")
    ct = load("contrasts")
    assert (len(ps), len(gr), len(sm), len(ct)) == (360, 10, 72, 36)
    q = json.load(open("physics_check.json"))["q"]
    arms = ["GrowingSlots-Kin", "Frozen-Slots-Kin", "WorkingMem-Kin", "StaticPrior-NoZ"]
    for name in ["Snake6", "Quad8"]:
        for seed in range(31, 36):
            d = dict(np.load(f"raw/{seed}_{name}.npz"))
            k = d["K"][:, :12]
            new = np.diff(k, axis=0, prepend=np.zeros((1, 12)))
            assert np.isin(new, [0, 1]).all()
            add = new.reshape(7, -1).sum(1) / 12
            row = gr[(gr.body == name) & (gr.seed == seed)].iloc[0]
            near(
                row.iloc[2:].to_numpy(float),
                [*add, sum(add[:6]), sum(add[1:3]), sum(add[3:6]), np.mean(add[3:6])],
            )
            t = np.arange(len(k))
            phase = t // 180 + 1
            for r in ps[(ps.body == name) & (ps.seed == seed)].itertuples():
                group = arms.index(r.arm)
                ii = (t % 180 < 50) & (
                    np.isin(phase, [4, 5, 6]) if r.phase == 456 else phase == r.phase
                )
                if r.phase == 70:
                    ii = t >= 1210

                def cut(key):
                    return d[key][ii, group * 12 : (group + 1) * 12].astype("d")

                o = cut("obs")
                near(r.NRMSE, np.sqrt(np.mean(np.square(cut("pred") - o[..., :11]))))
                near(r.MSE, np.mean(np.square(cut("target") - o[..., 0])))
                near(
                    r.red,
                    (
                        (abs(o[..., 0]) > 1.04 * q)
                        | (o[..., 11] > 0.65 * q)
                        | (abs(o[..., 12]) > 0.94 * q)
                    ).mean(),
                )
                # Auxiliary columns were reduced and serialized as float32. Compare exact round trips.
                for key, value in [("prior", r.prior), ("aux", r.observedTorque)]:
                    assert np.float32(value) == np.sqrt(cut(key).astype("f").mean())
                if group < 2 and r.phase in [4, 5, 6, 456]:
                    hits = []
                    for j in range(12):
                        origin = {
                            0: 1,
                            **{
                                int(k[i, j]): (int(phase[i]) if phase[i] > 1 else -2)
                                for i in np.flatnonzero(new[:, j])
                            },
                        }
                        hits.append(
                            [
                                origin.get(int(d["active"][i, j + group * 12]), -1)
                                == phase[i] - 3
                                for i in np.flatnonzero(ii)
                            ]
                        )
                    h = np.reshape(hits, (-1, 50))
                    near(
                        [r.hit, r.ever, r.first],
                        [
                            h.mean(),
                            h.any(1).mean(),
                            1 + np.c_[h, np.ones(len(h))].argmax(1).mean(),
                        ],
                    )
                else:
                    assert np.isnan([r.hit, r.ever, r.first]).all()
    for r in sm.itertuples():
        x = ps[(ps.body == r.body) & (ps.phase == r.phase) & (ps.arm == r.arm)]
        assert len(x) == 5
        near(x.iloc[:, 4:-2].mean().values, list(r)[4:-2])
        for key in ["prior", "observedTorque"]:
            assert (
                np.float32(getattr(r, key))
                == x[key].astype("float32").groupby(x.body).mean().iloc[0]
            )
    probs = []
    for r in ct.itertuples():
        sel = ps[(ps.body == r.body) & (ps.phase == r.phase)].sort_values("seed")
        get = lambda arm: sel[sel.arm == arm][r.metric].values
        a, b = get(arms[0]), get(r.control)
        m = 0.025 if r.phase == 70 and r.control == arms[2] else 0.0
        diff = a - b
        lo, hi = (
            stats.t.interval(0.95, 4, loc=np.mean(diff), scale=stats.sem(diff))
            if stats.sem(diff) > 0
            else [diff.mean()] * 2
        )
        prob = stats.ttest_1samp(diff, m).pvalue if stats.sem(diff) > 1e-15 else 1.0
        near(
            [r.G, r.C, r.diff, r.lo, r.hi, r.p, r.margin],
            [a.mean(), b.mean(), diff.mean(), lo, hi, prob, m],
        )
        probs.append(prob)
        assert r.passTest == bool(
            r.Holm < 0.05
            and hi < m
            and (r.control != arms[3] or a.mean() <= 0.8 * b.mean())
        )
    for p, h in zip(probs, ct.Holm):
        near(
            h, min(1, max(v * (36 - i) for i, v in enumerate(sorted(probs)) if v <= p))
        )
    stages = load("stages")
    assert len(stages) == 70
    for (body, seed), group in stages.groupby(["body", "seed"]):
        d = np.load(f"raw/{seed}_{body}.npz")
        active = d["active"][:, :12].reshape(7, 180, 12)
        initial = np.vstack([np.zeros(12), d["K"][179:-1:180, :12]])
        work = (active == -1).mean((1, 2))
        prior = (active == 0).mean((1, 2))
        fresh = (active > initial[:, None, :]).mean((1, 2))
        sensed = (d["obs"][:, :12, :, 11].max(2) > 0).reshape(7, -1).mean(1)
        near(
            group.sort_values("phase").iloc[:, 3:].values,
            np.c_[work, prior, 1 - work - prior - fresh, fresh, sensed],
        )

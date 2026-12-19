from pathlib import Path
import numpy as np, pandas as pd, json
from scipy.stats import t

arms = ["Growing", "Frozen", "Working", "Static"]
q = json.load(open("../m1_mujoco_soup_prior/physics.json"))["q"]


def read(f):
    d = dict(np.load(f))
    seed, task, name = f.stem.split("_")
    B = 12
    w, L = (350, 250) if task == "B" else (0, 150)
    s = d["obs"][w:]
    red = (
        np.maximum.reduce(
            [abs(s[..., 0]) / 1.04, s[..., 11] / 0.65, abs(s[..., 12]) / 0.94]
        )
        / np.float32(q)
        > 1
    )
    if w:
        red = np.take_along_axis(red, np.tile(d["hit"], (4, 1))[None], 2)

    def reshape(v):
        return v.reshape(-1, L, 4, B)

    return (
        int(seed),
        task,
        name,
        dict(
            mse=reshape(((s[..., 0] - d["target"][w:]) ** 2).astype(float).mean(-1)),
            red=reshape(red.mean(-1)),
            speed=reshape(d["dx"][w:] * 50),
        ),
        d["K"][w:, :B].reshape(-1, L, B),
        d["active"][w:, :B].reshape(-1, L, B),
    )


def records():
    rows = []
    growth = []
    for f in sorted(Path("raw").glob("*.npz")):
        seed, task, name, v, K, a = read(f)
        h = 50 if task == "A" else 100
        born = np.diff(K[:, -1], axis=0, prepend=0)
        for i in range(len(K)):
            key = dict(seed=seed, task=task, name=name, phase=i + 1)
            source = ({3: 0, 4: 1, 5: 2} if task == "A" else {2: 0, 3: 1}).get(i)
            hit = np.full(12, np.nan)
            fast = hit.copy()
            lag = hit.copy()
            if source is not None:
                match = (
                    (a[i, :50] == 0)
                    if not source
                    else (
                        (a[i, :50] > K[source - 1, -1]) & (a[i, :50] <= K[source, -1])
                    )
                )
                hit = match.mean(0)
                fast = match[:10].any(0)
                lag = np.where(match.any(0), match.argmax(0) + 1, 51)
            growth.append(
                dict(
                    **key,
                    K=K[i, -1].mean(),
                    added=born[i].mean(),
                    hit=hit.mean(),
                    fast=fast.mean(),
                    lag=lag.mean(),
                )
            )
            for j, arm in enumerate(arms):
                z = v["mse"][i, :, j]
                cal = np.lib.stride_tricks.sliding_window_view(z, 10, axis=0).mean(
                    -1
                ) <= 1.1 * z[-50:].mean(0)
                rec = np.where(cal.any(0), cal.argmax(0) + 10, len(z) + 1)
                for window, ix in [
                    ("acute", slice(h)),
                    ("tail", slice(-50, None)),
                    ("full", slice(None)),
                ]:
                    rows.append(
                        dict(
                            **key,
                            arm=arm,
                            window=window,
                            recover=rec.mean(),
                            **{k: x[i, ix, j].mean() for k, x in v.items()},
                        )
                    )
    return pd.DataFrame(rows), pd.DataFrame(growth)


def stats(df, g):
    out = []

    def add(group, name, metric, window, ctrl, x, y, margin=0):
        d = np.array(x) - np.array(y)
        mean = d.mean()
        se = d.std(ddof=1) / np.sqrt(5)
        assert len(d) == 5
        delta = mean - margin
        p = t.sf(abs(delta / se), 4) * 2 if se else 1.0
        ci = t.ppf(0.975, 4) * se
        out.append(
            dict(
                group=group,
                name=name,
                metric=metric,
                window=window,
                control=ctrl,
                growing=np.mean(x),
                baseline=np.mean(y),
                margin=margin,
                diff=mean,
                lo=mean - ci,
                hi=mean + ci,
                p=p,
                **dict(zip(["d" + str(i) for i in range(31, 36)], d)),
            )
        )

    for name in ["Snake6", "Quad8"]:

        def pair(task, phase, window, ctrl, metric, group, tag, margin=0):
            x = (
                df[
                    (df.task == task)
                    & (df.name == name)
                    & df.phase.isin(phase)
                    & (df.window == window)
                ]
                .groupby(["seed", "arm"])[metric]
                .mean()
                .unstack()
            )
            add(group, name, metric, tag, ctrl, x.Growing, x[ctrl], margin)

        for ctrl in arms[1:3]:
            for metric in ["mse", "red"]:
                pair("A", [4, 5, 6], "acute", ctrl, metric, 1, "P456")
            pair("A", [5], "acute", ctrl, "red", 1, "P5")
            if name == "Snake6":
                for metric in ["speed", "red"]:
                    for win in ["acute", "full"]:
                        pair("B", [4], win, ctrl, metric, 3, win)
        v = g[(g.name == name) & (g.task == "A")].pivot(
            index="seed", columns="phase", values="added"
        )
        add(2, name, "added", "P456", "P23", v[[4, 5, 6]].mean(axis=1), v[[2, 3]].mean(axis=1))
        for m, r in [("mse", 0.03), ("red", 0.02)]:
            pair("A", [7], "tail", "Working", m, 2, "P7", r)
    z = pd.DataFrame(out)
    ix = z.p.argsort()
    z.loc[ix, "holm"] = np.minimum(
        1, np.maximum.accumulate(z.p.values[ix] * np.arange(26, 0, -1))
    )
    z["passed"] = (z.holm < 0.05) & np.where(
        z.metric == "speed", z["diff"] > 0, z["diff"] < z.margin
    )
    return z


def audit():
    data = [dict(np.load(f)) for f in sorted(Path("raw").glob("*.npz"))]
    return dict(
        runs=len(data),
        trajectories=sum(len(d["initial"]) for d in data),
        max_mm=max(d["depth"].max() for d in data) * 1000,
        initial_max=max(d["initial"].max() for d in data),
        peak_reserved=int(max(d["peak"] for d in data)),
        q=q,
        **{k: int(sum(d[k] for d in data)) for k in ["backward", "grad", "nonfinite"]},
        matched_prefix=int(sum((d["hashes"][:, 0] != "").sum() for d in data)),
        mismatches=int(
            sum(
                (
                    (d["hashes"][:, 0] != "") & (d["hashes"][:, 0] != d["hashes"][:, 1])
                ).sum()
                for d in data
            )
        ),
    )


if __name__ == "__main__":
    df, g = records()
    assert df.seed.nunique() == 5 and len(df) == 1080
    for name, x in [
        ("per_seed", df),
        (
            "summary",
            df.groupby(["task", "name", "arm", "phase", "window"], as_index=False)[
                ["mse", "red", "speed", "recover"]
            ].mean(),
        ),
        ("slot_growth", g),
        ("contrasts", stats(df, g)),
    ]:
        x.to_csv("results/" + name + ".csv", index=False)
    Path("results/audit.json").write_text(json.dumps(audit(), indent=2))

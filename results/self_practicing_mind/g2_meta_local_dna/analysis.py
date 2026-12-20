from run_g2 import *
from scipy import stats
import pandas as pd
from itertools import product


def read(b, m, s):
    z = np.load(f"raw/{b}_{m}_{s}.npz")
    E = z["error"]
    U = z["update"]
    K = z["winner"]
    H = z["stiff"]
    A = (z["gate"] >= 0.5).sum(1)
    probe = z["probe"][:, :, 0].mean(1)
    i = np.flatnonzero(A[5250:7500] > A[5249])
    gap = 0.0
    if len(i):
        j = i[0] + 5250
        new = np.argmax((z["gate"][j] >= 0.5) & (z["gate"][j - 1] < 0.5))
        gap = H[j, 0] - H[j, new]
    success = (E[3900:4500] < 0.08) if not b else (z["state"][3900:4500, 0] > 0.5)
    return dict(
        body=BODIES[b],
        arm=ARMS[m],
        seed=s,
        s1=E[3900:4500].mean(),
        s2=E[4500:5250].mean(),
        s3=E[6900:7500].mean(),
        r2=E[7500:7600].mean(),
        r5=E[7500:7750].mean(),
        noise=E[4500:5250].mean() - E[3900:4500].mean(),
        pre=probe[0],
        post=probe[1],
        forget=probe[1] - probe[0],
        success=success.mean(),
        inv=(z["state"][:4500, 0] <= 0.5).mean() if b else 0.0,
        action=abs(z["action"][3900:4500]).mean(),
        p99=np.percentile(z["ns"], 99) / 1e6,
        early=U[:600].mean(),
        late=U[3900:4500].mean(),
        sleep=z["sleep"][3900:4500].mean(),
        a1=A[4499],
        a2=A[5249],
        a3=A[7499],
        a4=A[-1],
        gain=A[7499] - A[5249],
        gap=gap,
        false_noise=A[5249] - A[4499],
        c1=H[3900:4500, 0].mean(),
        c2=H[4500:5250, 0].mean(),
        sn1=z["snr"][3900:4500, 0].mean(),
        sn2=z["snr"][4500:5250, 0].mean(),
        h0=H[4499, 0],
        injured_new=(K[6900:7500] != 0).mean(),
        return0=(K[7500:7600] == 0).mean(),
        first0_ms=20 * np.argmax(np.r_[K[7500:] == 0, True]),
    )


def samples(df):
    for b in BODIES:

        def a(i):
            return (
                df[(df.body == b) & (df.arm == ARMS[i])]
                .sort_values("seed")
                .reset_index(drop=True)
            )

        p = a(0)
        for i in [1, 2, 3, 4]:
            fields = {
                1: ["s1"],
                2: ["s1", "noise", "r2"],
                3: ["s1", "noise", "r2"],
                4: ["s3"],
            }[i]
            if b == BODIES[1] and i in (2, 3):
                fields.append("success")
            for field in fields:
                yield (
                    b,
                    field + "_" + ARMS[i],
                    np.asarray(
                        (a(i)[field] - p[field]) * (-1 if field == "success" else 1)
                    ),
                )


def holm(v):
    order = np.argsort(v)
    return np.minimum(
        1, np.maximum.accumulate(np.asarray(v)[order] * np.arange(len(v), 0, -1))
    )[np.argsort(order)]


def tables():
    data = pd.DataFrame(
        [read(*args) for args in product(range(2), MODES, range(101, 113))]
    )
    tests = []
    for b, name, d in samples(data):
        mu = d.mean()
        sem = stats.sem(d)
        p = 2 * stats.t.sf(abs(mu) / sem, 11) if sem else float(mu == 0)
        ranks = stats.rankdata(abs(d[d != 0])) * np.sign(d[d != 0])
        w = np.mean(
            [
                abs(ranks @ np.array(sign)) >= abs(ranks.sum())
                for sign in product([-1, 1], repeat=len(ranks))
            ]
        )
        margin = stats.t.ppf(0.975, 11) * sem
        tests.append(
            dict(body=b, test=name, effect=mu, lo=mu - margin, hi=mu + margin, p=p, w=w)
        )
    c = pd.DataFrame(tests)
    for f in ["p", "w"]:
        c[f + "_holm"] = holm(c[f])
    paired = []
    for body, group in data.groupby("body"):
        values = group.pivot(index="seed", columns="arm", values="forget")
        for rival in ARMS[2:4]:
            d = values[rival] - values[ARMS[0]]
            radius = stats.sem(d) * stats.t.ppf(0.975, 11)
            paired.append(
                dict(
                    body=body,
                    rival=rival,
                    effect=d.mean(),
                    lo=d.mean() - radius,
                    hi=d.mean() + radius,
                )
            )
    return dict(
        matched_probe=pd.DataFrame(paired),
        per_seed=data,
        summary=data.drop(columns="seed")
        .groupby(["body", "arm"], sort=False)
        .mean()
        .reset_index(),
        emergence=data[
            ["body", "arm", "seed", *data.columns[data.columns.get_loc("early") :]]
        ],
        contrasts=c,
    )


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    for k, v in tables().items():
        v.to_csv("results/" + k + ".csv", index=False)

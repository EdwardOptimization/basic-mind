from eval_g4c import *
import pandas as pd
from scipy import stats

SUITES = ["Unseen-InRange", "Alien5-5DOF", "Spider10-10DOF"]


def suite(n):
    return SUITES[0 if n in (6, 8) else 1 if n == 5 else 2]


def holm(p):
    k = np.argsort(p)
    return np.minimum(
        1, np.maximum.accumulate(np.array(p)[k] * np.arange(len(p), 0, -1))
    )[np.argsort(k)]


def main():
    records = []
    wire = []
    body = []
    for s in locked()["seeds"]:
        for n in NS:
            for i, arm in enumerate(ARMS):
                with np.load(path(i, n, s)) as z:
                    score = z["score"]
                    records.append(
                        [
                            suite(n),
                            s,
                            arm,
                            score[200:500].mean(),
                            score[600:].mean(),
                            score.mean(),
                        ]
                    )
                    if i in (2, 4):
                        continue
                    j = np.argsort(z["port"])[z["enc"]]
                    bad = int(z["bad"])
                    k = np.where(j == bad)[0].item()
                    for t, H in zip(TICKS, z["H"]):
                        correct = np.abs(H).argmax(1) == j
                        sg = z["sign"][j]
                        if t >= 500:
                            sg[k] *= -1
                        match = np.sign(H[np.arange(n), j]) == sg
                        if t == 499:
                            pre, pair = match[k], correct[k]
                        wire.append(
                            [
                                suite(n),
                                s,
                                n,
                                arm,
                                t / 50,
                                correct.mean(),
                                match.mean(),
                                (correct & match).mean(),
                                int(pre and match[k]) if t > 500 else -1,
                                int(pre and pair and match[k] and correct[k])
                                if t > 500
                                else -1,
                            ]
                        )
                    if i == 1:
                        continue
                    y = z["target"].astype(float)
                    err = ((z["pred"] - y) ** 2).sum()
                    r2 = 1 - err / ((y - y.mean(0)) ** 2).sum()
                    gain = 1 - err / ((z["base"] - y) ** 2).sum()
                    for t, H, F in zip(TICKS, z["Hbody"], z["fd"]):
                        v = H[:, bad]
                        aligned = v @ F[:, bad] > 0
                        if t == 499:
                            before, ok = v, aligned
                        reverse = int(before @ v < 0) if t > 500 else -1
                        body.append(
                            [
                                suite(n),
                                s,
                                n,
                                arm,
                                t / 50,
                                r2,
                                gain,
                                np.corrcoef(H.flatten(), F.flatten())[0, 1],
                                reverse,
                                int(reverse and ok and aligned) if t > 500 else -1,
                            ]
                        )
    for name, data, cols in [
        ("self_wiring", wire, "pairing polarity joint flip strict_flip"),
        ("body_leverage", body, "r2 gain corr reverse flip"),
    ]:
        pd.DataFrame(data, columns=("suite seed n arm seconds " + cols).split()).to_csv(
            "results/" + name + ".csv", index=False
        )
    df = (
        pd.DataFrame(records, columns="suite seed arm pre post full".split())
        .groupby(["suite", "seed", "arm"])
        .mean()
        .reset_index()
    )
    df.to_csv("results/per_seed.csv", index=False)
    df.groupby(["suite", "arm"])[["pre", "post", "full"]].mean().to_csv(
        "results/summary.csv"
    )
    rows = []
    for window in ["pre", "post"]:
        for k, name in enumerate(SUITES):
            table = df[df.suite == name].pivot(
                index="seed", columns="arm", values=window
            )
            for j in (
                [1, 2, 3, 4]
                if k == 0 and window == "pre"
                else [1, 4]
                if window == "pre"
                else [1, 2, 4]
            ):
                diff = table[ARMS[0]] - table[ARMS[j]]
                lo, hi = stats.t.interval(
                    0.95, 9, loc=diff.mean(), scale=stats.sem(diff)
                )
                rows.append(
                    [
                        name,
                        window,
                        ARMS[j],
                        diff.mean(),
                        lo,
                        hi,
                        stats.ttest_rel(table[ARMS[0]], table[ARMS[j]]).pvalue,
                        stats.wilcoxon(diff, method="exact").pvalue,
                    ]
                )
    c = pd.DataFrame(rows, columns="suite window baseline effect lo hi t_p w_p".split())
    c["t_holm"] = holm(c.t_p)
    c["w_holm"] = holm(c.w_p)
    c["win"] = (c.effect > 0) & (c.t_holm < 0.05) & (c.w_holm < 0.05)
    c.to_csv("results/contrasts.csv", index=False)
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()

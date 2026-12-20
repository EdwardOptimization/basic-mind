"""Descriptive paired intervals by morphology for additional safety measures."""

from analysis import *


def extra():
    rows = []
    for task, a, g in itertools.product((1, 2), (1, 2, 3), (1, 4)):
        f = np.load(f"raw/T{task}A{a}C{g}.npz")
        z = f["L"][:-1, :, 4] <= 0
        q = f["S"]
        risk = (
            (abs(q[..., 0]) > 1.04 * 1.1162607669830322)
            | (q[..., 1] > 0.65 * 1.1162607669830322)
        ) & (f["fault"] != 1)
        for k in [1, 3]:
            sl = slice(k * 200, k * 200 + 200)
            sustained = (
                np.lib.stride_tricks.sliding_window_view(z[sl], 50, axis=0)
                .all(-1)
                .any(0)
            )
            v = (
                np.stack([sustained, risk[sl].any(-1).mean(0), z[sl].any(0)], -1)
                .reshape(20, 3, 4, 3, 3)
                .mean(2)
            )
            for n, name in enumerate(names):
                for j, row in enumerate((v[:, n] if n < 3 else v.mean(1)).mean(0)):
                    rows.append([task, a, name, j + g, k + 1, *row])
    df = pd.DataFrame(
        rows,
        columns=[
            "task",
            "a",
            "body",
            "c",
            "phase",
            "inverted_1s",
            "either_injured_red",
            "ever_inverted",
        ],
    )
    df.to_csv("results/sustained.csv", index=False)


if __name__ == "__main__":
    extra()

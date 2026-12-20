"""Post hoc physical and mechanistic checks, no changes to registered tests."""

from analysis_s0 import *


def diagnose():
    rows = []
    for f in sorted(Path("raw").glob("*.npz")):
        b, j, s = map(int, f.stem.split("_"))
        z = np.load(f)
        win = slice(3900, 4500)
        a = z["actions"][win]
        x = z["states"][win, -1]
        y = z["trace"][win]
        row = dict(
            body=BODIES[b],
            arm=ARMS[j],
            seed=s,
            abs_action=abs(a).mean(),
            awake_updates=y[:, 3].sum(),
            quiet_steps=y[:, 7].sum(),
            target_count=len(np.unique(z["goals"], axis=0)),
        )
        if b:
            r = 1 - 2 * np.sum(x[:, 4:6] ** 2, axis=1)
            goal = z["goals"][win, 2:]
            ve = np.linalg.norm(x[:, 13:15] - goal, axis=1)
            row.update(
                upright=r.mean(),
                velocity_error=ve.mean(),
                stationary_reference=np.linalg.norm(goal, axis=1).mean(),
            )
            np.testing.assert_allclose(
                1 - r + abs(x[:, 2] - 0.30) + ve + y[:, 1], y[:, 0], atol=1e-12
            )
        if j == 0:
            c, g, _ = z["snap"][179]
            row.update(unsilenced=(g > 0.5).mean(), hard=(c > 0.9).mean())
        rows.append(row)
    return pd.DataFrame(rows).fillna("NA")


if __name__ == "__main__":
    diagnose().to_csv("results/diagnostics.csv", index=False)

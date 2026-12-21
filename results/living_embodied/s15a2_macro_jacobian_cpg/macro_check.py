from stats import *


def test_macro(a):
    # Whole-window affine prediction for 270-300. Includes one tick of actuation lag.
    out = []
    for i, (seed, j, arm, _) in enumerate(a["tasks"]):
        if arm:
            continue
        r = a["rows"][i, 270:300].mean(0)
        M = a["diag"][i, list(a["ts"]).index(270), 96:108].reshape(3, 4)
        pred = M @ np.r_[1, r[7:10]]
        obs = r[4:7] / np.array([1000, 1000, 1])
        row = dict(
            seed=int(seed) + 8001,
            scene=scenes[j],
            progress=r[0],
            cos_theta=r[10],
            upright=int(a["rows"][i, :, 2].min() > 0),
        )
        for name, x in [("measured", obs), ("predicted", pred), ("drift", M[:, 0])]:
            for axis, v in zip(["vx", "vy", "yaw"], x):
                row[name + "_" + axis] = v
        row.update(
            planar_gap=1000 * np.linalg.norm(obs[:2] - pred[:2]),
            yaw_gap=abs(obs[2] - pred[2]),
        )
        out.append(row)
    return out


if __name__ == "__main__":
    rows = test_macro(np.load(P / "dev.npz"))
    save("macro_check.csv", rows)
    for s in scenes:
        b = [r for r in rows if r["scene"] == s]
        print(s, *[np.mean([r[k] for r in b]) for k in ["planar_gap", "yaw_gap"]])
    for r in rows[11:14]:
        print(r)

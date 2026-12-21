from stats import *

d = np.load(P / "dev.npz")
rows = d["rows"].reshape(5, 5, 8, 330, 12)
z = json.loads((P / "summary.json").read_text())
np.set_printoptions(precision=3, suppress=True, linewidth=150)
for arm, tab in z["arms"].items():
    print(
        arm,
        [
            (
                k,
                r["success"],
                r["with_capture"],
                r["upright"],
                round(r["mean"], 1),
                np.round(np.array(r["ci95"]) * 100, 1),
            )
            for k, r in tab.items()
        ],
    )
for k in arms[1:]:
    q = [r for r in z["paired"] if r["control"] == k and r["test"] == "McNemar"]
    print(k, sum(r["wins"] for r in q), sum(r["losses"] for r in q))
print("healthy")
for s in [0, 3]:
    r = rows[0, s, :, 10:30]
    print(r[:, :, 0].mean(1), r[:, :, 1].sum(), r[:, :, 0].mean())
records, diag = tables(d)
for t in [4, 29, 59, 60, 70, 120, 210, 269, 285, 300, 301, 305, 329]:
    tt = [r for r in diag if r["scene"] in ["front", "rear", "mask40"] and r["t"] == t]
    print(
        t,
        *[
            "%.5g" % np.mean([r[k] for r in tt])
            for k in [
                "cos_raw",
                "cos_J",
                "D_raw",
                "D_body",
                "D_H",
                "E_macro",
                "birth_mean",
            ]
        ],
        max(r["birth_max"] for r in tt),
    )
for j, s in enumerate(scenes):
    r = rows[0, j]
    print(
        s,
        np.array(
            [
                r[:, l:h, 0].mean()
                for l, h in [
                    (60, 90),
                    (240, 270),
                    (270, 300),
                    (300, 305),
                    (305, 310),
                    (300, 330),
                ]
            ]
        ),
    )
    print("pure", r[:, 270:300, 0].mean(1), r[:, 270:300, 1].sum(1))
    print("up, horizontal,vx,vy,yaw,commands,cos,abs", r[:, 270:300, 2:].mean((0, 1)))
print(
    "minimum p", min(r["p"] for r in z["paired"]), min(r["holm"] for r in z["paired"])
)
print("substep", (d["extra"][:40, 1] > 0).reshape(-1, 8).sum(1))

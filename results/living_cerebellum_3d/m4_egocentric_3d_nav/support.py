"""Descriptive contact diagnostic for the 60 Full quadrupeds."""

from soup_3d_m4 import *
import csv


def summarize(masks):
    pair = masks[np.isin(masks, [6, 9])]
    return [
        np.count_nonzero(masks == 9),
        np.count_nonzero(masks == 6),
        np.count_nonzero(np.diff(pair)),
        np.count_nonzero(masks == 0),
        np.count_nonzero(masks == 15),
    ]


def footmask(m, d):
    # distal link body IDs 3,5,7,9 correspond to the four legs.
    mask = 0
    force = np.empty(6)
    for i, c in enumerate(d.contact):
        idx = m.geom_bodyid[max(c.geom)]
        if idx in (3, 5, 7, 9):
            mj.mj_contactForce(m, d, i, force)
            if force[0] > 0:
                mask |= 1 << ((idx - 3) // 2)
    return mask


def collect():
    with open("results/support.csv", "w") as f:
        out = csv.writer(f)
        out.writerow("seed body diag9 diag6 alternations no_distal all_distal".split())
        for seed in range(31, 36):
            x = np.load(f"raw/{seed}_Quad8.npz")
            controls = x["u"]
            end = x["end"]
            for k in range(12):
                w = World("Quad8", seed, k)
                masks = []
                for i, u in enumerate(controls[:, k]):
                    w.move(u)
                    assert np.array_equal(w.pose()[0], end[i, k])
                    masks.append(footmask(w.m, w.d))
                out.writerow([seed, k, *summarize(np.array(masks))])


if __name__ == "__main__":
    collect()

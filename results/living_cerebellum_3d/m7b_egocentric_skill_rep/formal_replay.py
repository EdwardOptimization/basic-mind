from soup_3d_m7b import Body, np
from pathlib import Path
from l2_repertoire import PERIOD, HOLD, ZONE


def same(a, b):
    assert np.array_equal(a, b) and a.tobytes() == b.tobytes()


def metadata(f):
    seed, name, stage = f.stem.split("_")
    z = dict(np.load(f))
    assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind == "f")
    shape = {"E": (HOLD, 24), "A": (1000, 60), "B": (700, 48)}[stage]
    assert (
        z["depth"].shape == (*shape, 5)
        and z["depth"].max() < 0.026
        and z["gpu"] < 2.5 * 2**30
    )
    assert z["bank"].shape == (shape[1], 25) and z["bank"][0].nbytes == 100
    if stage != "E":
        e = np.load(f.with_name(f"{seed}_{name}_E.npz"))
        for j in range(shape[1] // 12):
            if stage == "A" and j == 2:
                continue
            src = 12 if stage == "A" and j == 3 else 0
            same(z["bank"][j * 12 : j * 12 + 12], e["bank"][src : src + 12])
        if stage == "A":
            assert not z["u"][:, -12:].any()
        else:
            same(z["fault"], (z["u"][:200, :12] ** 2).mean(0).argmax(1))
            for key in "s u xy yaw idx depth goal progress hit alpha".split():
                same(z[key][:200, :12], z[key][:200, 12:24])
            h = z["hashes"]
            same(h[:200, 0], h[:200, 1])
            assert len(set(h[199:, 1])) == 1 and len(set(h[199:, 0])) > 1
            assert (z["alpha"][:, 24:] == 1).all()
        off = z["offsets"]
        assert (
            np.all((abs(off) >= np.pi / 3) & (abs(off) <= 2 * np.pi / 3))
            and (off[:, 1:] * off[:, :-1] < 0).all()
        )
        hits = np.zeros(shape[1], int)
        xy = z["initial"]
        yaw = e["yaw"][-1]
        yaw = (
            np.tile(yaw[:12], shape[1] // 12)
            if stage == "B"
            else np.concatenate([np.tile(yaw[:12], 3), yaw[12:], yaw[:12]])
        )
        row = np.arange(shape[1]) % 12
        refresh = np.ones(shape[1], bool)
        goal = xy.copy()
        for i, new in enumerate(z["xy"]):
            angle = yaw + off[row, hits]
            goal[refresh] = (
                xy[refresh] + np.stack([np.cos(angle), np.sin(angle)], 1)[refresh]
            )
            same(goal, z["goal"][i])
            if i % PERIOD == 0:
                delta = np.arctan2(*(goal - xy).T[::-1]) - yaw - z["bank"][:, 24]
                delta = (delta + np.pi) % (2 * np.pi) - np.pi
                idx = np.where(abs(delta) < ZONE, 0, np.where(delta > 0, 1, 2))
                if stage == "A":
                    idx[12:24] = idx[-12:] = 0
            same(idx, z["idx"][i])
            d = np.linalg.norm(goal - new, axis=1)
            same(np.linalg.norm(goal - xy, axis=1) - d, z["progress"][i])
            refresh = d <= 0.22
            same(refresh, z["hit"][i])
            hits += refresh
            xy, yaw = new, z["yaw"][i]
    return (
        int(np.prod(shape)),
        float(z["depth"].max()),
        int(z["gpu"]),
        float(z["seconds"]),
    )


def replay_machine(arg):
    directory, seed, name = arg
    folder = Path(directory)
    e = dict(np.load(folder / f"{seed}_{name}_E.npz"))
    count = 0
    import copy

    for stage in "EAB":
        f = folder / f"{seed}_{name}_{stage}.npz"
        if not f.exists():
            continue
        z = e if stage == "E" else dict(np.load(f))
        if stage == "E":
            ends = []
        for j in range(z["u"].shape[1]):
            w = Body(name, seed, 0 if seed < 3 else 8, j % 12)
            assert w.start == 0
            if stage != "E":
                w.d = copy.copy(ends[j % 12 + 12 * int(stage == "A" and 36 <= j < 48)])
            same(w.d.subtree_com[1, :2], z["initial"][j])
            for i, u in enumerate(z["u"][:, j]):
                if stage == "B" and i == 200:
                    w.injure("flip", z["fault"][j % 12])
                same(np.array(w.tick(u)), z["depth"][i, j])
                same(w.obs()[0], z["s"][i, j])
                same(w.d.subtree_com[1, :2], z["xy"][i, j])
                r = w.d.xmat[1]
                assert np.arctan2(r[3], r[0]) == z["yaw"][i, j]
                count += 1
            if stage == "E":
                ends.append(w.d)
    return count

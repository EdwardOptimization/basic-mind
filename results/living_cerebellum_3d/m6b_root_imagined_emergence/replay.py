from soup_3d_m6b import *


def replay(path):
    seed, name, kind, a, h = path.stem.split("_")
    seed = int(seed)
    d = dict(np.load(path))
    B = 12 if kind == "A" else 36
    L = 600 if kind == "A" else 700
    assert d["u"].shape[:2] == (L, B)
    assert all(np.isfinite(x).all() for k, x in d.items() if k != "hashes")
    assert not d["start"].any() and d["peak"] <= 2.5 * 2**30
    assert d["depth"].max() < 0.026
    if a == "3":
        assert not d["u"].any()
    if B == 36:
        for key in ["s", "alpha", "u", "xy", "root", "depth"]:
            x = d[key][:300]
            assert x[:, :12].tobytes() == x[:, 12:24].tobytes()
        assert len(set(d["hashes"][300:])) == 1
        assert np.all(d["alpha"][299:, 12:24] == d["alpha"][299, 12:24])
        assert np.all(d["alpha"][:, 24:] == 1)
    bearings = np.random.default_rng([seed, 6, 77]).uniform(-np.pi / 3, np.pi / 3, 12)
    for k in range(B):
        b = k % 12
        w = Body(name, seed, 6, b)
        ang = bearings[b]
        assert np.allclose(
            w.d.subtree_com[1, :2] + 1.2 * np.array([np.cos(ang), np.sin(ang)]),
            d["target"][k],
            atol=1e-12,
            rtol=0,
        )
        if B == 36:
            rms = np.sqrt((d["u"][:300, :12] ** 2).mean(0))[b]
            j = np.random.default_rng([seed, 6, 78, b]).choice(
                np.flatnonzero(rms >= np.median(rms))
            )
            assert j == d["j"][b] and rms[j] > 0
        for i, u in enumerate(d["u"][:, k]):
            if i == 300 and B == 36:
                if kind == "flip":
                    w.m.actuator_gear[j, 0] *= -1
                else:
                    w.m.dof_damping[j + 6] *= 15
                    w.m.actuator_gear[j, 0] *= 0.05
            w.d.ctrl[:] = u
            for sub in range(5):
                if sub < 4:
                    mj.mj_step(w.m, w.d)
                else:
                    mj.mj_forward(w.m, w.d)
                assert (
                    max([0.0] + [-c.dist for c in w.d.contact]) == d["depth"][i, k, sub]
                )
            for key, value in [
                ("s", w.obs()[0]),
                ("xy", w.d.subtree_com[1, :2]),
                ("root", w.d.xmat[1].reshape(3, 3)),
            ]:
                assert np.array_equal(d[key][i, k], value), (path, k, i, key)
    return B, L * B


if __name__ == "__main__":
    from multiprocessing import Pool

    files = sorted(Path("raw").glob("*.npz"))
    with Pool(8) as pool:
        print(np.sum(pool.map(replay, files, chunksize=1), axis=0))

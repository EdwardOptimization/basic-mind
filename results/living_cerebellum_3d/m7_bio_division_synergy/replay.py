from soup_3d_m7 import Body, np, mj, Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing


def equal(a, b):
    assert np.array_equal(a, b) and np.asarray(a).tobytes() == np.asarray(b).tobytes()


def replay(path, metadata_only=False):
    seed, name, part = path.stem.split("_")
    d = dict(np.load(path))
    b = part == "B"
    L = 600 if b else 1700
    u = d["u"]
    assert u.shape[:2] == (L, 48)
    assert not d["start"].any() and d["depth"].shape == (L, 48, 5)
    assert d["depth"].max() < 0.026 and d["peak"] <= 2.5 * 2**30
    assert all(np.isfinite(x).all() for x in d.values() if x.dtype.kind == "f")
    assert d["slots"][0, 0, 0].nbytes == 32
    rng = np.random.default_rng([int(seed), 7, 77])
    angle = rng.uniform(-np.pi / 4, np.pi / 4, 12)
    direction = np.stack([np.cos(angle), np.sin(angle)], 1)
    if b:
        other = np.load(str(path).replace("_B.npz", "_A.npz"))
        prefix = other["u"][:, :12]
        equal(d["slots"], np.broadcast_to(other["slots"][-1, 0], d["slots"].shape))
        equal(d["j"], np.mean(u[:200, :12] ** 2, 0).argmax(1))
        for key in ("s", "xy", "u", "alpha", "progress", "depth"):
            equal(d[key][:200, :12], d[key][:200, 12:24])
        h = d["hashes"]
        equal(h[:201, 0], h[:201, 1])
        assert len(set(h[200:, 1])) == 1 and len(set(h[200:, 0])) > 1
        assert (d["alpha"][:, 24:] == 1).all()
        equal(
            d["alpha"][200:, 12:24],
            np.broadcast_to(d["alpha"][199, 12:24], d["alpha"][200:, 12:24].shape),
        )
    else:
        assert not u[:, 36:].any()
        equal(d["slots"][30:], np.broadcast_to(d["slots"][30], d["slots"][30:].shape))
        draws = rng.standard_normal((31, 12, 2, 4), dtype="f")
        equal(d["slots"][:30, 1], 0.18 * draws[:30])
        for a in [0, 2]:
            equal(d["slots"][0, a], 0.18 * draws[0])
    if metadata_only:
        return (u.shape[0] * u.shape[1], d["depth"].size, int(b))
    for j in range(48):
        k = j % 12
        w = Body(name, int(seed), 7, k)
        assert w.start == 0
        goal = w.d.subtree_com[1, :2] + 2 * direction[k]
        if b:
            for a in prefix[:, k]:
                w.tick(a)
                if np.linalg.norm(goal - w.d.subtree_com[1, :2]) < 0.15:
                    goal += 2 * direction[k]
        equal(goal, d["goal"][j])
        equal(w.d.subtree_com[1, :2], d["initial"][j])
        for i, a in enumerate(u[:, j]):
            if b and i == 200:
                w.m.actuator_gear[d["j"][k], 0] *= -1
            w.d.ctrl[:] = a
            for sub in range(5):
                if sub == 4:
                    mj.mj_forward(w.m, w.d)
                else:
                    mj.mj_step(w.m, w.d)
                assert (
                    max(0.0, -w.d.contact.dist.min(initial=0)) == d["depth"][i, j, sub]
                )
            equal(w.d.subtree_com[1, :2], d["xy"][i, j])
            equal(w.obs()[0], d["s"][i, j])
    return L * 48


def replay_all():
    files = sorted(Path("raw").glob("*.npz"))
    assert len(files) == 30
    with ProcessPoolExecutor(
        10, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return sum(pool.map(replay, files))

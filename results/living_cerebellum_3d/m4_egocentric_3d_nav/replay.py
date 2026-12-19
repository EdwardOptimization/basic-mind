from soup_3d_m4 import *
from egocortex_3d import Cortex, sensor
from slots_m4 import Bank
from support import footmask, summarize


def same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), (
        a.shape,
        b.shape,
    )


def replay(path):
    seed, name = path.stem.split("_")
    x = dict(np.load(path))
    assert x["u"].shape[:2] == (1000, 96)
    assert all(np.isfinite(v).all() for k, v in x.items() if k != "digest")
    assert x["depth"].max() < 0.026 and not x["initial"].any()
    for k in range(12):
        first = np.flatnonzero(x["slots"][:, k, 0])[0]
        same(x["digest"][: first + 1, k], x["digest"][: first + 1, k + 12])
        for field in "p h target end up u depth red choices e d goal torque".split():
            same(x[field][: first + 1, k + 48], x[field][: first + 1, k + 60])
            same(x[field][:, k + 60], x[field][:, k + 72])
    assert not x["choices"][:160].sum(0).any()
    for f in [-1, 1]:
        for b in [-1, 1]:
            assert (((x["choices"][:160] == [f, b]).all(2)).sum(0) == 40).all()
    # Test both original and rigidly transformed navigation streams through independent stateful controllers.
    theta = 0.732
    rot = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    shift = np.array([1.25, -0.83])
    geom = World(name, int(seed), 0).geometry()
    for transform in (False, True):
        nav = Cortex(
            geom,
            np.tile([[1, 1], [-1, -1], [1, -1], [-1, 1]], (24, 1)),
            np.arange(96) // 12 != 1,
        )
        banks = [Bank(len(geom[0]), l < 12) for l in range(24)]
        risk = np.zeros(96)
        tilt = np.zeros(96)
        for i in range(1000):
            p, h, r = (x[f][i] for f in ["p", "h", "target"])
            if transform:
                p, h, r = p @ rot + shift, h @ rot, r @ rot + shift
            e, d = sensor(p, h, r)
            same(e, x["e"][i])
            same(d, x["d"][i])
            out = nav.step(e, d, risk, tilt)
            same(out, x["goal"][i])
            same(nav.choice, x["choices"][i])
            risk = x["red"][i].mean(1)
            tilt = np.maximum(0, 1 - x["up"][i])
            for l, b in enumerate(banks):
                z = l + 48
                b.observe(
                    x["u"][i, z],
                    x["torque"][i, z],
                    np.zeros_like(out[z]),
                    np.zeros_like(out[z]),
                    nav.choice[z],
                    i >= 160,
                )
                assert tuple(x["slots"][i, l]) == (len(b.slots), b.active)
    q = json.loads(checked("physics.json").read_text())["q"]
    for j in range(96):
        w = old.Body(name, int(seed), 504, j % 12)
        m, d = w.m, w.d
        lift = depth(d)
        if lift:
            d.qpos[2] += lift + 0.002
            mj.mj_forward(m, d)
        assert depth(d) == 0
        mu = m.geom_friction[:, 0].copy()
        gear = m.actuator_gear[:, 0].copy()
        motors = np.random.default_rng([int(seed), j % 12, 405]).choice(
            m.nu, 2, replace=False
        )
        same(motors, x["hitidx"][j])
        sign = (-1) ** j
        refresh = True
        contacts = []
        for i, u in enumerate(x["u"][:, j]):
            if j >= 48 and i in [250, 500, 750]:
                m.geom_friction[:, 0] = mu if i == 500 else 0.1
                m.actuator_gear[:, 0] = gear
                if i != 500:
                    m.actuator_gear[motors, 0] *= -1
                mj.mj_forward(m, d)
            p = d.subtree_com[1, :2]
            h = d.xmat[1, [0, 3]]
            same(p, x["p"][i, j])
            same(h, x["h"][i, j])
            if refresh:
                goal = p + 0.65 * (
                    0.5 * h + sign * np.sqrt(0.75) * np.array([-h[1], h[0]])
                ) / np.linalg.norm(h)
                sign *= -1
            assert np.max(abs(goal - x["target"][i, j])) < 1e-12, (
                i,
                j,
                goal,
                x["target"][i, j],
                h,
                p,
            )
            d.ctrl[:] = u
            for sub in range(5):
                if sub < 4:
                    mj.mj_step(m, d)
                else:
                    mj.mj_forward(m, d)
                assert depth(d) == x["depth"][i, j, sub]
            same(p, x["end"][i, j])
            assert d.xmat[1, 8] == x["up"][i, j]
            refresh = np.linalg.norm(goal - p) <= 0.18
            if name == "Quad8" and j < 12:
                contacts.append(footmask(m, d))
            obs = w.obs()[0]
            same(obs[:, 12], x["torque"][i, j])
            red = (
                np.maximum.reduce(
                    [abs(obs[:, 0]) / 1.04, obs[:, 11] / 0.65, abs(obs[:, 12]) / 0.94]
                )
                / q
                > 1
            )
            assert np.array_equal(red, x["red"][i, j])
        if contacts:
            rows = np.loadtxt(
                "results/support.csv", delimiter=",", skiprows=1, dtype=int
            )
            assert np.array_equal(
                rows[(int(seed) - 31) * 12 + j],
                [int(seed), j, *summarize(np.array(contacts))],
            )
    return path.stem, float(x["depth"].max())

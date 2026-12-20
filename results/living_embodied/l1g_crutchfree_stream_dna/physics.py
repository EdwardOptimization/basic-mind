"""Independent Python Quad replay. The perturbed copy receives the exact same intended commands."""

from base import *


def check(pair):
    path, dead = pair
    seed = int(path.stem.split("_")[-1])
    z = np.load(path)
    assert z.shape == (16500, 50) and np.isfinite(z).all()
    q = Quad(seed)
    q.reset()
    shadow = Quad(seed)
    shadow.reset()
    _, forces = weather(seed, len(z))
    noise = np.random.default_rng(80000 + seed)
    perturb = noise.normal(0, 100, (len(z), 2))
    bad = np.array(dead)
    substeps = 0

    def hook(d, j):
        nonlocal substeps
        if damaged:
            assert d.qfrc_actuator[6 + dead[0]] == d.qfrc_actuator[6 + dead[1]] == 0
            substeps += 1

    q.hook = hook
    shadow.hook = hook

    def state(d):
        return (
            d.qpos.tobytes()
            + d.qvel.tobytes()
            + d.qacc_warmstart.tobytes()
            + d.xmat.tobytes()
        )

    for i, r in enumerate(z):
        damaged = 3000 <= i < 15000
        fail = dead if damaged else ()
        u = r[11:19].astype("f")
        if dead == (1, 3):
            assert np.max(abs(q.goal - r[48:])) < 1e-11
        before = shadow.obs()
        shadow.d.qfrc_actuator[:] = noise.normal(0, 100, 14)
        shadow.d.actuator_force[:] = noise.normal(0, 100, 8)
        assert before.shape == (38,) and before.tobytes() == shadow.obs().tobytes()
        # Quad.step applies prev with one tick of latency. Inject on actuator
        # side of the delay, after observing the intact efference copy.
        if damaged:
            shadow.prev[bad] += perturb[i]
        x, v, cap = q.step(u, fail, forces[i])
        y, w, c = shadow.step(u, fail, forces[i])
        assert (
            state(q.d) == state(shadow.d)
            and x.tobytes() == y.tobytes()
            and v == w
            and c == cap
        )
        if dead == (1, 3):
            assert q.d.qpos.tobytes() == r[19:34].tobytes()
            assert q.d.qvel.tobytes() == r[34:48].tobytes()
            assert (
                abs(v * 1000 - r[0]) < 1e-8 and cap == r[1] and q.d.xmat[1, 8] == r[2]
            )
    assert substeps == 96000
    return dict(
        file=path.name,
        dead=dead,
        commands=len(z),
        bad_torque_checks=substeps * 2,
        shadow_bit_difference=0,
        torque_sensor_difference=0,
    )


if __name__ == "__main__":
    print(check((Path("raw/L1e-HandRef_101.npy"), (1, 3))))

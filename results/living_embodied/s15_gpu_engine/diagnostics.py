"""Targeted checks independent of full 330-second GPU and CPU replays."""

import runtime
import numpy as np
import warp as wp
import mujoco as mj
from gpu_engine import Engine, init
from atlas import Atlas, update
from warp_brain import Brain


def atlas_checks():
    rng = np.random.default_rng(7012)
    W = 24
    model = Atlas(W)
    values = np.zeros((W, 4), "f")
    values[:, 3] = 0.841345
    model.values.assign(values)
    slots = np.zeros((W, 5), "i")
    slots[:, 0] = np.arange(1, W + 1)
    model.slots.assign(slots)
    centers = rng.normal(0, 0.6, (W, 24, 3)).astype("f")
    centers[:, 0] = 0
    model.c.assign(centers)
    q = rng.uniform(0, 1, (W, 24)).astype("f")
    q[np.arange(W)[:, None], np.arange(24)[None, :]] = np.where(
        np.arange(24) < slots[:, 0, None], q, 0
    )
    model.q.assign(q)
    acc = np.tile([500.0, 0.0, 0.0], (W, 1)).astype("f")
    model.acc.assign(acc)
    st = wp.array(np.full((W, 5), 50, "i"), dtype=int)
    up = wp.array(np.ones((W, 8), "f"), dtype=float)
    wp.launch(update, W, [st, up, *model.args])
    vals = model.values.numpy()
    sizes = model.slots.numpy()[:, 0]
    assert np.array_equal(sizes, np.minimum(24, np.arange(2, 26)))
    actual = model.c.numpy()
    assert np.allclose(actual[np.arange(23), np.arange(1, 24)], [3, 0, 0])
    err = []
    for i, m in enumerate(sizes[:-1]):
        x = actual[i, :m].astype("d")
        x -= x.mean(0)
        V = 0.5 * np.linalg.slogdet(np.eye(3) + x.T @ x / (m * 0.1225))[1] / np.log(2)
        rho = (q[i, :m].sum() - 0.4 * q[i, 0] + 0.4 * np.exp(-9 / 0.245)) / m
        err.append(abs(vals[i, :3] - np.array([rho, V, V * rho])))
    assert np.max(err) < 5e-6 and np.allclose(actual[-1], centers[-1])
    # Test command choice on a stationary window and the six-second timer.
    a = Atlas(2)
    b = Brain(2, 8, "B")
    b.birth(np.zeros((2, 60), "f"))
    state = wp.zeros((2, 5), dtype=int)
    up = wp.array(np.ones((2, 8), "f"), dtype=float)
    for sec in range(6):
        a.tick(state, b)
        state.assign(np.full((2, 5), (sec + 1) * 50, "i"))
        a.finish(state, up)
        assert np.all(a.slots.numpy()[:, 2] == (sec == 5))
    assert np.allclose(a.values.numpy()[:, 3], 0.841345)
    a.tick(state, b)
    rho = 1 - 0.6**6
    assert np.allclose(
        b.cmd.numpy()[4],
        0.35 + 1.15 * (rho - 0.841345) / (1 - 0.841345 + 0.05),
        atol=2e-6,
    )
    return dict(
        centered_volume_rho_K_max_error=float(np.max(err)),
        cap=24,
        frontier_after_seconds=6,
    )


def field_checks():
    result = {}
    for body, calm in [("quad", False), ("crawler", False), ("quad", True)]:
        fields = [0, 1, 2] if body == "quad" else [3]
        W = len(fields)
        e = Engine(body, W, "B" if calm else "A", start=8001, calm_healthy_only=calm)
        n = e.n
        jobs = np.zeros((W, 3), "i")
        jobs[:, 0] = fields
        e.prepare(np.zeros((W, 61 if calm else 60), "f"), jobs)
        m = e.m
        xml = mj.MjModel.from_xml_path(str(runtime.XML / (body + ".xml")))
        d = mj.MjData(xml)
        mj.mj_forward(xml, d)
        e.launch(1)
        wp.synchronize()
        d.xfrc_applied[1] = e.d.xfrc_applied.numpy()[0, 1]
        for _ in range(4):
            mj.mj_step(xml, d)
        err = np.max(abs(e.d.qvel.numpy()[0] - d.qvel))
        assert err < 1e-5
        active_error = 0.0
        for tick in (2999, 3000, 14999, 15000):
            st = e.state.numpy()
            st[:, 0] = tick
            e.state.assign(st)
            e.brain.out.fill_(0.11)
            e.launch(1)
            wp.synchronize()
            for i, f in enumerate(fields):
                injured = 3000 <= tick < 15000 and not calm
                mask = [10, 160, 0, 40][f] if injured else 0
                bad = (mask >> np.arange(n)) & 1
                kp = np.where((np.arange(n) % 2 == 1) & (f == 2) & injured, 4.8, 16)
                assert np.array_equal(m.actuator_gear.numpy()[i, :, 0], 1 - bad)
                assert np.allclose(
                    m.dof_damping.numpy()[i, 6:], np.where(bad, 10, 0.36)
                )
                assert np.allclose(m.actuator_gainprm.numpy()[i, :, 0], kp)
                assert np.allclose(m.actuator_biasprm.numpy()[i, :, 1], -kp)
                length = e.d.actuator_length.numpy()[i]
                expected = np.clip(kp * (0.68 * 0.11 - length), -4, 4) * (1 - bad)
                actual = e.d.qfrc_actuator.numpy()[i, 6:]
                active_error = max(active_error, float(abs(expected - actual).max()))
                assert active_error < 2e-6 and not actual[bad.astype(bool)].any()
        e.collect(15001)
        assert e.stats["checks"] == (0 if calm else 16 * (2 if n == 8 else 1))
        if calm:
            assert np.allclose(e.atlas.values.numpy()[:, 3], 0.59)
        result[body + ("_calm" if calm else "")] = dict(
            first_tick_qvel=float(err), actuator_max_error=active_error, **e.stats
        )
    return result


if __name__ == "__main__":
    import json

    init()
    d = dict(atlas=atlas_checks(), fields=field_checks())
    print(d)
    open("results/diagnostics.json", "w").write(json.dumps(d, indent=2))

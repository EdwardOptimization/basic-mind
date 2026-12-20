from run_l1d import *


def replay(path):
    k, s = map(int, path.stem.split("_"))
    z = dict(np.load(path))
    assert all(np.isfinite(v).all() for v in z.values())
    assert z["U"].shape == (16500, 8) and abs(z["U"]).max() <= 1
    if k in (0, 1, 4):
        assert not z["counts"].any() and z["buffer"] == 0
    else:
        assert z["counts"][0] > 0 and z["buffer"] == z["r"][:, 4].sum()
    n, F = noise(s)
    r = z["r"]
    U = z["U"]
    q = Quad(s)
    x = q.reset()
    m = q.m
    d = q.d
    assert d.ncon == 0 and m.opt.timestep == 0.005 and m.geom_contype.all()
    cf = mj.MjData(m)
    rng = np.random.default_rng(50000 + 10 * s + k)
    torque = np.zeros((2, 8))
    gate = Gate()
    stream = (
        Stream(s, 0.001, 0.22, 0.85, torch.load(B).numpy())
        if k == 0
        else Stream(s, 0.004, 0.35, 0.94)
        if k == 1
        else None
    )
    latched = False
    # Integrate an independent shadow continuously, ignoring only the two motor commands during injury.
    for i, u in enumerate(U):
        assert (x + n[i]).tobytes() == z["X"][i].tobytes()
        latched = k != 4 and (gate.active or (k == 3 and latched))
        assert latched == r[i, 4] and gate.active == r[i, 9]
        if stream:
            assert stream.act(z["X"][i], latched).tobytes() == u.tobytes()
            assert r[i, 5] == latched
        if not latched:
            assert u.tobytes() == np.tanh(trunk(z["X"][i])[1]).tobytes()
        dead = 3000 <= i < 15000
        if i in (3000, 15000):
            m.actuator_gear[1:4:2, 0] = 0 if dead else 1
            m.dof_damping[7:10:2] = 10 if dead else 0.36
        old = np.linalg.norm(q.goal - d.qpos[:2])
        d.ctrl[:] = q.prev * 0.68
        cf.ctrl[:] = d.ctrl
        d.xfrc_applied[1, :3] = cf.xfrc_applied[1, :3] = F[i]
        if dead:
            cf.ctrl[1:4:2] = 0.68 * rng.uniform(-1, 1, 2)
            assert not m.actuator_gear[1:4:2].any()
        pen = 0.0
        for _ in range(4):
            mj.mj_step(m, d)
            mj.mj_step(m, cf)
            assert (
                d.qpos.tobytes() == cf.qpos.tobytes()
                and d.qvel.tobytes() == cf.qvel.tobytes()
                and d.qacc.tobytes() == cf.qacc.tobytes()
            )
            if dead:
                if i < 4000 or i >= 12000:
                    torque[int(i >= 12000)] += (
                        d.actuator_force * d.actuator_moment
                    ) ** 2
                for a in (d, cf):
                    assert (
                        a.actuator_moment.shape == (8,)
                        and not a.actuator_moment[1:4:2].any()
                    )
                    assert not (
                        a.actuator_force[1:4:2] * a.actuator_moment[1:4:2]
                    ).any()
            if d.ncon:
                pen = max(pen, -d.contact.dist.min())
        assert d.qpos.tobytes() + d.qvel.tobytes() == z["states"][i].tobytes()
        q.prev = u
        new = np.linalg.norm(q.goal - d.qpos[:2])
        cap = new < 0.22
        if cap:
            q.spawn()
        x = q.obs()
        assert (
            (old - new) * 50 * 1000 == r[i, 0]
            and cap == r[i, 1]
            and (x[24] > 0.7) == r[i, 2]
            and pen * 1000 == r[i, 3] < 26
        )
        if stream and latched:
            stream.learn(z["X"][i], u, (old - new) * 50, x + n[i + 1])
        gate.observe(z["X"][i], u, x + n[i + 1])
        assert q.goal.tobytes() == r[i, 7:9].tobytes()
    assert (
        abs(d.time - 330) < 1e-6
        and not d.warning.number.any()
        and not cf.warning.number.any()
    )
    for log in z["probe"]:
        q = Quad(s)
        q.reset()
        for j, row in enumerate(log):
            _, v, c = q.step(row[3:11].astype("f"), (), F[j])
            assert row[0] == v * 1000 and row[1] == c and row[2] == q.pen * 1000 < 26
            assert row[11:].tobytes() == q.d.qpos.tobytes() + q.d.qvel.tobytes()
    assert np.array_equal(z["probe"][0, :, 3:11], U[:1500])
    assert np.percentile(r[:, 6], 99) < 1e6
    return path.stem, np.sqrt(torque / np.array([[4000], [12000]]))

from run_l1e import *
import mujoco as mj


def check(pair):
    s, k = pair
    torch.Tensor.backward = torch.autograd.backward = torch.autograd.grad = blocked
    torch.set_grad_enabled(False)
    a = dict(np.load(f"raw/{s}_{k}.npz"))
    assert all(np.isfinite(b).all() for b in a.values())
    q = Quad(s)
    x = q.reset()
    m, d = q.m, q.d
    assert d.ncon == 0 and m.opt.timestep == 0.005 and m.opt.disableflags == 0
    gate = Gate(8)
    dna = torch.load("raw/stream_dna.pt", weights_only=True).numpy()
    assert dna.nbytes == 896
    ag = Stream(8, 128, basis_load(), s, k == 2, dna if k == 0 else None, k < 3)
    noise, f = weather(s, 16500)
    rnd = np.random.default_rng(80000 + 5 * s + k).uniform(-1, 1, (16500, 2))
    for i in range(16500):
        ag.tick()
        obs = x + noise[i]
        h, y = net(obs)
        on = k != 4 and gate.check(obs)
        u = ag.act(h, y) if on else np.tanh(y)
        if k != 4:
            gate.predict(obs, u)
        assert u.tobytes() == a["actions"][i].tobytes()
        if k in (0, 1, 3):
            assert ag.xi.tobytes() == a["xi"][i].tobytes()
        old = np.linalg.norm(q.goal - d.qpos[:2])
        d.ctrl[:] = q.prev * 0.68
        d.xfrc_applied[1, :3] = f[i]
        injured = 3000 <= i < 15000
        m.actuator_gear[1:4:2, 0] = 0 if injured else 1
        m.dof_damping[7:10:2] = 10 if injured else 0.36
        if injured:
            d.ctrl[1:4:2] = rnd[i]
        pen = 0.0
        for j in range(4):
            mj.mj_step(m, d)
            if injured:
                for channel in (1, 3):
                    assert (
                        m.actuator_gear[channel, 0] == 0
                        and d.moment_rownnz[channel] == 1
                    )
                    assert (
                        d.actuator_moment[d.moment_rowadr[channel]]
                        * d.actuator_force[channel]
                        == 0.0
                    )
            assert (
                d.qpos.tobytes() + d.qvel.tobytes() + d.qacc.tobytes()
                == a["sub"][i, j].tobytes()
            ), (s, k, i, j)
            if d.ncon:
                pen = max(pen, -d.contact.dist.min())
        new = np.linalg.norm(q.goal - d.qpos[:2])
        v = (old - new) * 50
        if new < 0.22:
            q.spawn()
        q.prev = u.copy()
        x = q.obs()
        w = ag.w
        if on:
            ag.update(v)
        assert np.array_equal(
            np.delete(a["log"][i], 4),
            [
                v,
                new < 0.22,
                x[24] > 0.7,
                on,
                pen,
                np.linalg.norm(w - ag.w),
                np.linalg.norm(ag.w),
                *q.goal,
            ],
        )
        if k != 2:
            assert ag.w.tobytes() == a["weights"][i].tobytes()
        if k >= 3:
            assert not ag.w.any()
    assert not gate.mask.any()
    probe = Quad(s)
    x = probe.reset()
    total = 0
    for i in range(1500):
        u = np.tanh(net(x + noise[i])[1])
        x, v, _ = probe.step(u, force=f[i])
        total += v
        assert (
            u.tobytes() == a["actions"][i].tobytes()
            and probe.d.qpos.tobytes() + probe.d.qvel.tobytes()
            == a["sub"][i, -1, :29].tobytes()
        )
    assert np.array_equal(a["probe"], [total / 1500, 1])
    return pair


if __name__ == "__main__":
    with Pool(10) as p:
        print(p.map(check, [(s, k) for s in range(101, 111) for k in range(5)], 1))

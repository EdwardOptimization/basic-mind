"""Independent deployment driver. Reconstruct physics and feed a noisy dummy channel."""

from run_m5 import *
from soup_3d_m5 import mj


@t.no_grad()
def replay(seed, n, hp, f):
    net = load(seed)
    bodies = [Body(n, seed, 505, 3000 + j % 12).setup() for j in range(48)]
    A = T(np.stack([b.A for b in bodies]))
    N = A.size(-1)
    memory = SlotBank(net, A, [hp] * 48, t.arange(48, device=D) < 12)
    noise = np.random.default_rng([seed, N, 94])
    dummy = np.random.default_rng([seed, N, 771])

    def input12(S):
        x = np.empty((48, N, 13), "f")
        x[..., :12] = np.stack(S)
        x[..., 12] = dummy.standard_normal((48, N))
        return sensors(x)

    prev = A[:, :, 0] * 0
    phi = T(np.arange(N) * 1.2)
    steps = T(np.arange(1266))[:, None]
    target = 0.78 * t.sin(steps * 0.19 + phi) + 0.16 * t.cos(steps * 0.37 - phi)
    logs = {k: [] for k in f if k != "A"}
    max_depth = 0
    for phase, (mass, friction) in enumerate(
        [(1, 0.8), (2.5, 0.8), (1, 0.04)] * 2 + [(2.5, 0.04)]
    ):
        for body in bodies:
            m = body.m
            m.body_mass[:] = body.base[0] * mass
            m.body_inertia[:] = body.base[1] * mass
            m.geom_friction[:, 0] = friction
            mj.mj_setConst(m, mj.MjData(m))
            mj.mj_forward(m, body.d)
        X, Q = zip(*(b.obs() for b in bodies))
        for j in range(180):
            i = phase * 180 + j
            s = input12(X)
            R = T(np.stack(Q))
            z = memory.z.clone()
            z[36:] = 0
            eps = T(noise.standard_normal((2, 12, 24, N), dtype="f")).repeat(1, 4, 1, 1)
            prev, cost = plan(net, s, R, A, z, prev, target[i : i + 5], eps)
            a = shell(s, prev)
            pred, h = net(s, a, A, R, z)
            d = np.zeros((48, 5))
            for bidx, (b, u) in enumerate(zip(bodies, a.cpu().numpy())):
                b.d.ctrl[:] = u
                for k in range(5):
                    if k < 4:
                        mj.mj_step(b.m, b.d)
                    else:
                        mj.mj_forward(b.m, b.d)
                    d[bidx, k] = -np.min(b.d.contact.dist, initial=0.0)
            max_depth = max(max_depth, d.max())
            X, Q = zip(*(b.obs() for b in bodies))
            y = input12(X)
            state = memory.observe(s, a, R, y)
            record = dict(
                s=s,
                R=R,
                a=a,
                y=y,
                goal=target[i].expand_as(a),
                z=z,
                pred=pred,
                h=h,
                state=state,
                depth=T(np.maximum(d, 0.0)),
                cost=cost,
            )
            for k, v in record.items():
                logs[k].append(v)
    assert max_depth < 0.026
    return dict(
        A=A.cpu().numpy(), **{k: t.stack(v).cpu().numpy() for k, v in logs.items()}
    )

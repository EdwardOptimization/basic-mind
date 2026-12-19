from cortex_l2 import *
from dev import params
import numpy as np
import time

names = [
    "L2+NoZ-MPC",
    "SingleLayer-L1",
    "L2+Causal-NoInterrupt",
    "Full-3Layer",
    "Frozen-3Layer",
    "L2+PureReflex",
    "Babble+Reflex",
]
suites = dict(
    InDist=[3, 4], Scale=[6, 8, 10], Topo=[5, 7], PolarityFlip=[4, 6], JointLock=[4, 6]
)
B = 24


def cases():
    for seed in range(31, 36):
        for j, (suite, ns) in enumerate(suites.items()):
            for n in ns:
                yield seed, suite, n, 930000 + seed * 1000 + j * 20 + n


def validate():
    cfg = json.loads(Path("frozen.json").read_text())
    for p, h in cfg["sha"].items():
        assert sha(p) == h, p
    return cfg


# Static NoZ first, followed by independent causal arms. Only Single has velocity cost.
class Mixed(Causal):
    def predict(self, s, a, A):
        u = self.alpha[:, None] * a[1:] + self.beta[:, None]
        p, r = self.net(s, t.cat([a[:1], u]), t.zeros_like(s), A)
        y = mv(self.res.W[:, None].mT, features(s[1:], u, A))
        p[1:] += y[..., :8]
        r[1:] += y[..., 8]
        return p, r.sigmoid()


@t.no_grad()
def mpc(s, A, bank, goal, prev, knots, lr, lu):
    v = s[:, None].expand(-1, K, -1, -1, -1)
    score = peak = 0
    for j in range(H):
        u = (prev[:, None] + knots[0] * (1 - j / 5) + knots[1] * (j / 5)).clamp(-1, 1)
        u[:, 0] = prev
        u[:, 1] = 0
        if not j:
            first = u
        v, r = bank.predict(v, shell(v, u), A)
        peak = peak + v.abs().amax()
        e = v[..., 0] - goal[j, :, None]
        e[1] = v[1, ..., 4] - 0.35
        score = score + (e.square() + lr * r + lu * u.square()).mean(-1)
    elite = score.topk(6, dim=1, largest=False).indices
    return first.gather(1, elite[..., None].expand(-1, -1, -1, s.size(-2))).mean(
        1
    ), peak + score.abs().amax()


def pack(values):
    return t.cat([x[-2:].reshape(2, B, -1) for x in values], -1)


@t.no_grad()
def episode(seed, suite, n, world, config):
    check_mode()
    net = load(seed)
    weights = [p.clone() for p in net.parameters()]
    fault = suite if suite in ("PolarityFlip", "JointLock") else ""
    Cnt = 7 if fault else 6
    env = SoupEnv(world, n, B, 600, fault, Cnt)
    hit = env.it.gi_frame.f_locals["gen"].gi_frame.f_locals["hit"][:B].clone()
    A = env.A
    # Uninjured panels omit Frozen. L2 order PD, Static, NoInterrupt, Full, [Frozen].
    M = Cnt - 2
    brain = Cortex(A, B, [config] * M, [0, 0, 0, 1, 1][:M])
    s = env.s.view(Cnt, B, n, 8)
    bank = Mixed(net, s[1:M], [params] * (M - 1))
    prev = t.zeros_like(s[..., 0])
    phase = t.rand(B, n, device=D) * 6.283185
    freq = t.rand(B, n, device=D) * 12 + 4
    lr, lu = [v[:, None, :, None].clone() for v in (brain.lr, brain.lu)]
    lr[1] = 0.4
    lu[1] = 0.01
    rows = []
    checks = []
    evidence = []
    snapshots = []

    def cortex_order(v):
        return t.cat([v[-2:-1], v[:1], v[2:M]])

    for i in range(600):
        frozen = bool(fault and i >= 300)
        g = brain.g.clone()
        goal = brain.target(i)
        targets = t.cat([goal[:, 1:2], goal[:, 1:2] * 0, goal[:, 2:]], 1)
        prev[:M], cost = mpc(
            s[:M],
            A,
            bank,
            targets,
            prev[:M],
            t.randn(2, K, B, n, device=D) * 0.6,
            lr,
            lu,
        )
        prev[-2] = (2 * (goal[0, 0] - s[-2, ..., 0]) - 0.35 * s[-2, ..., 1]).clamp(
            -1, 1
        )
        prev[-1] = (phase + freq * 0.02 * i).sin()
        x = env.x
        z = env.step(prev.flatten(0, 1)).view_as(s)
        a = env.actions[-1].view_as(prev)
        cost += bank.update(s[1:M], a[1:M], A, z[1:M], i, frozen)
        dx = (env.x - x).view(Cnt, B)
        red = (reflex(z) >= 0.5).float()
        alarm, end = brain.observe(
            i,
            cortex_order(dx),
            cortex_order(red),
            t.cat([t.zeros_like(red[:2]), bank.mod[1:]]),
            candidates(B),
            frozen,
        )

        def reorder(v, default=0):
            pad = t.full_like(v[:1], default)
            return t.cat([v[1:2], pad, v[2:], v[:1], pad])

        def injured(v):
            return (v * hit).sum(-1)

        alpha = t.ones_like(red)
        alpha[1:M] = bank.alpha
        rows.append(
            t.stack(
                [
                    dx,
                    red.mean(-1),
                    injured(red),
                    injured(alpha),
                    reorder(injured(g), 1),
                    reorder(alarm),
                    reorder(end),
                    injured((z[..., 7].abs() >= 0.72).float()),
                    reorder((g * (1 - hit)).sum(-1) / (n - 1), 1),
                    reorder(injured(brain.fire)),
                    reorder((brain.fire * (1 - hit)).sum(-1) / (n - 1)),
                    reorder(brain.errors[..., 0]),
                    reorder(brain.errors[..., 1]),
                ],
                -1,
            )
        )
        fast = pack([*bank.state(), *brain.state()])
        if fault:
            snapshots.append(fast)
            if i < 300:
                evidence.append(pack([v[2:M] for v in (prev, a, z, targets[0], dx)]))
        checks.append(
            cost
            + brain.peak
            + sum(
                v.abs().amax()
                for v in [
                    s,
                    z,
                    a,
                    prev,
                    goal,
                    env.E[-1],
                    fast,
                    *bank.state(),
                    *brain.state(),
                ]
            )
        )
        s = z
    data = t.stack(rows).cpu().numpy()
    audit = t.stack(checks).cpu().numpy()
    assert np.isfinite(data).all() and np.isfinite(audit).all()
    extra = {}
    if fault:
        snaps = t.stack(snapshots).cpu().numpy()
        trace = t.stack(evidence).cpu().numpy()
        assert snaps[:300, 0].tobytes() == snaps[:300, 1].tobytes()
        assert trace[:, 0].tobytes() == trace[:, 1].tobytes()
        assert all(x.tobytes() == snaps[299, 1].tobytes() for x in snaps[300:, 1])
        extra = dict(states=snaps, trace=trace)
    assert all(
        not p.requires_grad and t.equal(p, q) for p, q in zip(net.parameters(), weights)
    )
    check_mode()
    np.savez(
        f"raw/{seed}_{suite}_{n}.npz",
        data=data,
        checks=audit,
        hit=hit.cpu().numpy(),
        calls=list(calls.values()),
        peak=t.cuda.max_memory_reserved(),
        world=world,
        **extra,
    )


if __name__ == "__main__":
    cfg = validate()
    for case in cases():
        start = time.time()
        path = Path("raw/%s_%s_%s.npz" % case[:3])
        assert not path.exists()
        episode(*case, cfg["chosen"])
        print(*case, t.cuda.max_memory_reserved(), time.time() - start, flush=True)

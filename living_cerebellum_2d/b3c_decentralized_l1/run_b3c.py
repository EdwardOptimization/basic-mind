from cortex_l2 import *
from dev import params, base, zp
import numpy as np
import time


def names(fault):
    return (
        ["Decent-NoZ-MPC", "Global-Full"]
        + (
            []
            if fault
            else ["Global-ZeroPrior", "Decent-ZeroPrior", "Decent-FixedStanding"]
        )
        + ["Decent-Full"]
        + (["Decent-Frozen"] if fault else [])
        + ["L2+PureReflex", "Babble+Reflex"]
    )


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


class Mixed(Causal):
    def predict(self, s, a, A):
        k = slice(self.ng, None)
        u = self.alpha[k, None] * a[1:] + self.beta[k, None]
        p, r = self.net(s, t.cat([a[:1], u]), t.zeros_like(s), A)
        y = mv(self.res.W[k, None].mT, features(s[1:], u, A))
        p[1:] += y[..., :8]
        r[1:] += y[..., 8]
        return p, r.sigmoid()

    def glob(self, s, a, A):
        k = slice(self.ng)
        u = self.alpha[k, None] * a + self.beta[k, None]
        p, r = self.net(s, u, t.zeros_like(s), A)
        y = mv(self.res.W[k, None].mT, features(s, u, A))
        return p + y[..., :8], (r + y[..., 8]).sigmoid()


@t.no_grad()
def mpc(s, A, bank, goal, prev, knots, lr, lu, ledger):
    v = s[:, None].expand(-1, K, -1, -1, -1)
    score = peak = 0
    for j in range(H):
        u = (prev[:, None] + knots[0] * (1 - j / 5) + knots[1] * (j / 5)).clamp(-1, 1)
        u[:, 0] = prev
        u[:, 1] = 0
        if not j:
            first = u
        v, r = bank.glob(v, shell(v, u), A)
        peak = peak + v.abs().amax()
        e = v[..., 0] - goal[j, :, None]

        score = score + (e.square() + lr * r + lu * u.square()).mean(-1)
    ledger.append((v.size(1), j + 1))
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
    arms = names(fault)
    Cnt = len(arms)
    env = SoupEnv(world, n, B, 600, fault, Cnt)
    hit = env.it.gi_frame.f_locals["gen"].gi_frame.f_locals["hit"][:B].clone()
    A = env.A
    # Uninjured panels omit Frozen. L2 order PD, Static, NoInterrupt, Full, [Frozen].
    M = Cnt - 2
    brain = Cortex(
        A, B, [base] * (5 if fault else 4), [0, 0, 1, 1, 1][: (5 if fault else 4)]
    )
    if not fault:
        zero = Zero(A, B, [zp(config[-1])] * 3, True)
    ng = 1 if fault else 2
    split = ng + 1
    hp = local_hp(env.s, [config] * (M - ng), A)
    ledger = []
    s = env.s.view(Cnt, B, n, 8)
    bank = Mixed(net, s[1:M], [params] * (M - 1))
    # Reproduce B3b's three-arm calibration GEMM at N3.
    if n==3:
        import copy
        pieces=[]
        for sl in [slice(0,3),slice(3,5)]:
            b=copy.copy(bank)
            b.res=copy.copy(bank.res)
            b.res.W,b.res.b=bank.res.W[sl],bank.res.b[sl]
            for key in ('base','high','sigma','delta','short','alpha','beta','mod'):
                setattr(b,key,getattr(bank,key)[sl])
            pieces.append(b)
    prev = t.zeros_like(s[..., 0])
    phase = t.rand(B, n, device=D) * 6.283185
    freq = t.rand(B, n, device=D) * 12 + 4
    bank.ng = ng
    lr, lu = base[1:3]
    rows = []
    checks = []
    evidence = []
    snapshots = []

    def branch(v):
        return t.cat([v[-2:-1], v[:2], v[2 if fault else 5 : M]])

    def merged(v, w=None, default=0):
        return t.cat(
            [v[1:3]]
            + ([] if fault else [w])
            + [v[3:], v[:1], t.full_like(v[:1], default)]
        )

    def part(v):
        return t.cat([v[:1], v[split:M]])

    for i in range(600):
        frozen = bool(fault and i >= 300)
        g = merged(brain.g, None if fault else zero.g, 1)
        psi = merged(brain.psi, None if fault else zero.psi)
        goal = brain.target(i)
        targets = t.cat(
            [goal[:, 1:3]] + ([] if fault else [zero.target(i)]) + [goal[:, 3:]], 1
        )
        noise = t.randn(2, K, B, n, device=D)
        prev[1:split], cost = mpc(
            s[1:split],
            A,
            bank,
            targets[:, 1:split],
            prev[1:split],
            noise * 0.6,
            lr,
            lu,
            ledger,
        )
        act, peak = local(
            part(s),
            A,
            bank.predict,
            t.cat([targets[:, :1], targets[:, split:]], 1),
            part(prev),
            noise,
            lr,
            lu,
            hp,
            ledger,
        )
        prev[0] = act[0]
        prev[split:M] = act[1:]
        cost += peak
        prev[-2] = (2 * (goal[0, 0] - s[-2, ..., 0]) - 0.35 * s[-2, ..., 1]).clamp(
            -1, 1
        )
        prev[-1] = (phase + freq * 0.02 * i).sin()
        x = env.x
        z = env.step(prev.flatten(0, 1)).view_as(s)
        a = env.actions[-1].view_as(prev)
        if n==3:
            for b,sl in zip(pieces,[slice(1,4),slice(4,6)]):
                cost+=b.update(s[sl],a[sl],A,z[sl],i,False)
        else:
            cost += bank.update(s[1:M], a[1:M], A, z[1:M], i, frozen)
        dx = (env.x - x).view(Cnt, B)
        red = (reflex(z) >= 0.5).float()
        noise = candidates(B)
        mod = t.cat([t.zeros_like(red[:1]), bank.mod, t.zeros_like(red[-2:])])
        alarm, end = brain.observe(
            i, branch(dx), branch(red), branch(mod), noise, frozen
        )
        if not fault:
            az, _ = zero.observe(i, dx[2:5], red[2:5], mod[2:5], noise, False)
            cost += zero.peak + sum(x.abs().amax() for x in zero.state())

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
                    injured(g),
                    merged(alarm, None if fault else az),
                    *psi.unbind(-1),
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
    assert ledger == [(64, 6), (32, 6), (32, 6)] * 600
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
        arms=arms,
        ledger=ledger,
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

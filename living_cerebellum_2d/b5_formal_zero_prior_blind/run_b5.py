from blind_wrapper import *
from models import load
from claimer import pure, geometry, excite
from cortex_l2 import SymCortex, signs
from additive import Zero, candidates
from soup_step import sha
import time

O, I, E, L, N, A, F = (
    "Oracle-ZeroPrior KinCausal-ZeroPrior Causal-EndRoot-ZeroPrior Causal-B4Root-ZeroPrior NoGraph-ZeroA-ZeroPrior B3c-Additive-ZeroPrior FixedStanding".split()
)
main = [O, I, E]
arms = {"A": [O, I, E, L, N, A, F], "B": main + ["Frozen-" + l for l in main]}
params = [0.005, 0.6, 0, 0.01, 0]
config = [1, 0.8, 0.35, 4, 0.01]
base = [50, 0.3, 0.006, 0.08, 8, 0.01, 1, 0.48, 0.97]


def cases():
    for seed in range(31, 36):
        for part, ns in [("A", [3, 4, 6, 8, 10, 5, 7]), ("B", [4, 6])]:
            for n in ns:
                yield seed, part, n, 5000000 + 1000 * seed + 100 * (part == "B") + n


def packed(bank, brain):
    return (
        t.cat([v.reshape(len(v), B, -1) for v in (*bank.state(), *brain.state())], -1)
        .contiguous()
        .view(t.uint8)
    )


@t.no_grad()
def episode(seed, part, n, world, grid):
    check_mode()
    dev = part == "dev"
    if dev:
        assert seed in (1, 2) and n in (3, 4)
    fault = part == "B"
    labels = [O, E] * len(grid) if dev else arms[part]
    m = len(labels)
    d = m - 2 if part == "A" else m
    net = load(seed)
    saved = [v.clone() for v in net.parameters()]
    body = BlindBodyWrapper(world, n, m, False, "PolarityFlip" if fault else "", 600)
    u = excite(n, B, 0.36, 125)
    trace = body.start(u)
    p, s, a, e = pure(u, trace[..., [1, 4, 5, 7]])
    k = t.tensor(geometry(trace.cpu().numpy()), device=D)
    truth = (body.p, body.sign, body.graph)
    routes = {
        O: truth,
        A: truth,
        F: truth,
        I: (p, s, k),
        E: (p, s, e),
        L: (p, s, a),
        N: (p, s, t.zeros_like(a)),
    }
    selected = [routes[l.removeprefix("Frozen-")] for l in labels]
    pair, sign, g = [t.stack(v) for v in zip(*selected)]
    acc = t.stack([scores(*r, body) for r in selected])
    sg = signs(world, B)
    brain = SymCortex(
        g[:d], sg, [v for v in grid for _ in range(2)] if dev else grid * d
    )
    if d < m:
        old = Zero(g[d:], B, [base] * 2, True)
    state = body.sense()
    bank = Causal(net, state, [params] * m)
    hp = local_hp(state, [config] * m, g)
    prev = t.zeros_like(state[..., 0])
    rows = []
    peaks = []
    ledger = []
    plans = []
    snap = {}
    checks = []
    for i in range(600):
        freeze = fault and i >= 300
        if fault and i == 300:
            before = packed(bank, brain)[3:].clone()
            snap["before"] = before.cpu().numpy()
        if i % 50 == 0:
            plans.append((brain.psi if d == m else t.cat([brain.psi, old.psi])).clone())
        goal = brain.target(i)
        if d < m:
            goal = t.cat([goal, old.target(i)], 1)
        prev, cost = local(
            state,
            g,
            bank.predict,
            goal,
            prev,
            t.randn(2, K, B, n, device=D),
            0.3,
            0.006,
            hp,
            ledger,
        )
        wires = (prev * sign).gather(2, pair.argsort(2))
        pos = body.env.x
        z = body.send(wires)
        dx = (body.env.x - pos).view(m, B)
        cost += bank.update(state, shell(state, prev), g, z, i, freeze)
        red = (reflex(z) >= 0.5).float()
        noise = t.rand(B, 128, 4, device=D)
        brain.observe(i, dx[:d], red[:d], noise, sg, freeze)
        if d < m:
            old.observe(i, dx[d:], red[d:], bank.mod[d:], noise * 2 - 1, False)
            cost += old.peak + sum(v.abs().amax() for v in old.state())
        peaks.append(
            cost
            + brain.peak
            + sum(v.abs().amax() for v in (*brain.state(), *bank.state()))
            + z.abs().amax()
        )
        rows.append(t.stack([dx * 50000, red.mean(-1)], -1))
        if fault:
            q = packed(bank, brain)
            if freeze:
                checks.append((q[3:] == before).all())
            else:
                r = t.cat(
                    [
                        q,
                        *[
                            v.reshape(m, B, -1).contiguous().view(t.uint8)
                            for v in (z, wires, prev, dx)
                        ],
                    ],
                    -1,
                )
                checks.append((r[:3] == r[3:]).all())
        state = z
    if fault:
        snap["after"] = packed(bank, brain)[3:].cpu().numpy()
        snap["checks"] = t.stack(checks).cpu().numpy()
        assert snap["checks"].all()
    assert body.steps == 750 and ledger == [(32, 6)] * 1200
    assert all(
        t.equal(x, y) and not y.requires_grad for x, y in zip(saved, net.parameters())
    )
    assert all(
        t.isfinite(t.stack(v)).all()
        for v in (peaks, rows, body.env.E, body.env.actions, plans)
    )
    check_mode()
    return dict(
        **{
            key: v.cpu().numpy()
            for key, v in dict(
                data=t.stack(rows),
                accuracy=acc,
                codes=u,
                trace=trace,
                pair=pair,
                sign=sign,
                graphs=g,
                plans=t.stack(plans),
                depth=brain.depth,
            ).items()
        },
        peak=t.cuda.max_memory_reserved(),
        counts=[*calls.values(), body.steps, len(ledger)],
        **snap,
    )


def validate():
    cfg = json.loads(Path("frozen.json").read_text())
    for path, h in cfg["sha"].items():
        assert sha(path) == h, path
    return cfg


if __name__ == "__main__":
    cfg = validate()
    for case in cases():
        path = Path("raw/%s_%s_%s.npz" % case[:3])
        if path.exists():
            continue
        start = time.time()
        result = episode(*case, [cfg["chosen"]])
        with open("raw/partial", "wb") as out:
            np.savez(out, **result)
        Path("raw/partial").rename(path)
        print(path, time.time() - start, result["peak"], flush=True)

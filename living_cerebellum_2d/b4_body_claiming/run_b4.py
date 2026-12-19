from soup_step import *
from models import load
from blind_wrapper import *
from cortex_l2 import Cortex, candidates
from claimer import claim, excite
import time

O, Ca, Ki, N, W, R, Fc, Fk, Os = (
    "Oracle-A Inferred-Causal Inferred-KinCausal NoGraph-ZeroA WrongGraph-Random Pure-Reflex Frozen-Causal Frozen-KinCausal Oracle-WrongSign".split()
)
panels = {
    "PostureTrack": [3, 4, 6, 8, 10, 5, 7],
    "Shuffled+Sign": [3, 4, 6],
    "Crawl": [3, 4, 6, 8, 10],
    "PolarityFlip": [4, 6],
}
params = [0.005, 0.6, 0, 0.01, 0]
config = [1.0, 0.8, 0.35, 4, 0.01]
base = [50, 0.3, 0.006, 0.08, 8, 0.002, 1, 0.48, 0.97]


def cases():
    for seed in range(31, 36):
        for j, (task, ns) in enumerate(panels.items()):
            for n in ns:
                yield seed, task, n, 4000000 + seed * 1000 + 100 * j + n


def arms(task):
    return [O, Ca, Ki, N, W] + {
        "PostureTrack": [R],
        "Shuffled+Sign": [Os, R],
        "Crawl": [],
        "PolarityFlip": [Fc, Fk],
    }[task]


def pack(bank):
    return t.cat([v.flatten(2) for v in bank.state()], -1)


@t.no_grad()
def episode(seed, task, n, world, hp):
    check_mode()
    walk = task in ("Crawl", "PolarityFlip")
    fault = task == "PolarityFlip"
    signed = task == "Shuffled+Sign"
    T = 600 if walk else 240
    labels = arms(task)
    count = len(labels)
    m = count - int(not walk)
    net = load(seed)
    initial = [v.clone() for v in net.parameters()]
    body = BlindBodyWrapper(world, n, count, signed, task if fault else "", T)
    u = excite(n, B, *hp[:2])
    trace = body.start(u)
    p, s, a, k = claim(u, trace, hp[2:])
    # privileged baselines constructed exclusively in the evaluation harness
    truth = (body.p, body.sign, body.graph)
    one = t.ones_like(s)
    routes = {
        O: truth,
        Ca: (p, s, a),
        Ki: (p, s, k),
        N: (*truth[:2], a * 0),
        W: (body.random, one, body.tree),
        Os: (body.p, one, body.graph),
        R: (body.p, one, a * 0),
    }
    routes[Fc] = routes[Ca]
    routes[Fk] = routes[Ki]
    accuracy = t.stack([scores(*routes[l], body) for l in (Ca, Ki, W)])
    pair, sign, graphs = [t.stack(v) for v in zip(*(routes[l] for l in labels))]
    assert all(
        t.equal(v[:2], t.stack([x, x])) for v, x in zip((pair[1:], sign[1:]), (p, s))
    )
    assert t.equal(graphs[1], a) and t.equal(graphs[2], k)
    assert t.equal(body.sense(), trace[-1:].expand(count, -1, -1, -1))
    state = body.sense()
    graph = graphs[:m]
    brain = Cortex(graph, B, [base] * m, [1] * m) if walk else None
    bank = Causal(net, state[:m], [params] * m)
    local_params = local_hp(state, [config] * m, graph)
    prev = t.zeros_like(state[..., 0])
    phase = t.rand(B, n, device=D) * 6.283185
    speed = t.rand(B, n, device=D) * 0.055 + 0.045
    goals = 1.65 * (phase + speed * t.arange(T + 7, device=D)[:, None, None]).sin()
    rows = []
    ledger = []
    peaks = []
    snap = {}
    if fault:
        hit = (
            body.env.it.gi_frame.f_locals["gen"]
            .gi_frame.f_locals["hit"][:B]
            .gather(1, body.obs)
        )
    for i in range(T):
        freeze = fault and i >= 300
        if fault and i == 300:
            before = pack(bank)
            assert t.equal(before[1:3], before[-2:])
            snap["before"] = before[-2:].cpu().numpy()
        goal = (
            brain.target(i)
            if walk
            else goals[i + 1 : i + 7, None].expand(-1, m, -1, -1)
        )
        act, cost = local(
            state[:m],
            graph,
            bank.predict,
            goal,
            prev[:m],
            t.randn(2, K, B, n, device=D),
            *base[1:3],
            local_params,
            ledger,
        )
        prev[:m] = act
        wires = (prev * sign).gather(2, pair.argsort(2))
        pos = body.env.x
        z = body.send(wires)
        dx = (body.env.x - pos).view(count, B)
        # efference copy computed from perceived state, no physical actions returned
        cost += bank.update(state[:m], shell(state[:m], act), graph, z[:m], i, freeze)
        red = (reflex(z) >= 0.5).float()
        if walk:
            brain.observe(i, dx, red, bank.mod, candidates(B), False)
            cost += brain.peak + sum(v.abs().amax() for v in brain.state())
        cost += sum(v.abs().amax() for v in bank.state())
        peaks.append(cost)
        target = goal[0] if walk else goals[i + 1]
        error = (z[..., 0] - target).square().mean(-1)
        alpha = (bank.alpha * hit).sum(-1) if fault else dx * 0
        rows.append(t.stack([error, red.mean(-1), dx * 50000, alpha], -1))
        state = z
    if fault:
        snap["after"] = pack(bank)[-2:].cpu().numpy()
        assert snap["before"].tobytes() == snap["after"].tobytes()
        assert t.equal(t.stack(rows)[:300, 1:3], t.stack(rows)[:300, -2:])
    assert body.steps == T + 150 and ledger == [(32, 6)] * (T * 2)
    assert all(
        t.equal(x, y) and not y.requires_grad for x, y in zip(initial, net.parameters())
    )
    assert all(
        t.isfinite(t.stack(v)).all()
        for v in (body.env.E, body.env.actions, peaks, rows)
    )
    check_mode()
    return dict(
        data=t.stack(rows).cpu().numpy(),
        accuracy=accuracy.cpu().numpy(),
        trace=trace.cpu().numpy(),
        codes=u.cpu().numpy(),
        pair=pair.cpu().numpy(),
        sign=sign.cpu().numpy(),
        graphs=graphs.cpu().numpy(),
        depth=brain.depth.cpu().numpy() if walk else np.zeros(0, "f"),
        peak=t.cuda.max_memory_reserved(),
        counts=[calls["grad"], calls["backward"], body.steps, len(ledger)],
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
        result = episode(*case, cfg["hp"])
        with open("raw/partial", "wb") as out:
            np.savez(out, **result)
        Path("raw/partial").rename(path)
        print(path, round(time.time() - start, 2), result["peak"], flush=True)

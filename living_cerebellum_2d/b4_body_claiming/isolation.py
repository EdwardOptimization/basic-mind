"""Paired interference test. Poison every privileged row in a controller batch."""

from run_b4 import *


@t.no_grad()
def interference(f, task, seed, hp):
    check_mode()
    net = load(seed)
    v = lambda key: t.tensor(f[key], device=D)
    u, x = v("codes"), v("trace")
    p, s, a, k = claim(u, x, hp)
    # Geometry channels cannot affect the causal route.
    corrupt = x.clone()
    corrupt[..., [0, 2, 3]] = 0
    changed = claim(u, corrupt, hp)
    for j, y in enumerate((p, s, a)):
        assert t.equal(y, changed[j])
    walk = task in ("Crawl", "PolarityFlip")
    g = v("graphs")
    if not walk:
        g = g[:-1]
    m, b, n, _ = g.shape
    t.manual_seed(seed + n)
    noise = t.randn(2, K, b, n, device=D)
    target = t.rand(H, m, b, n, device=D)

    def trial(poison):
        graph = g.clone()
        state = x[-1].expand(m, -1, -1, -1).clone()
        if poison:
            for i in [0, *range(3, m)]:
                graph[i].fill_(0)
                state[i].fill_(-0.3125)
        assert t.equal(graph[1], a) and t.equal(graph[2], k)
        bank = Causal(net, state, [params] * m)
        goal = Cortex(graph, b, [base] * m, [1] * m).target(0) if walk else target
        act, cost = local(
            state,
            graph,
            bank.predict,
            goal,
            t.zeros_like(state[..., 0]),
            noise,
            *base[1:3],
            local_hp(state, [config] * m, graph),
            [],
        )
        cost += bank.update(state, shell(state, act), graph, state, 0, False)
        assert t.isfinite(cost)
        return [
            v[1:3].contiguous().cpu().numpy().tobytes()
            for v in (goal[0], act, *bank.state())
        ]

    assert trial(False) == trial(True)

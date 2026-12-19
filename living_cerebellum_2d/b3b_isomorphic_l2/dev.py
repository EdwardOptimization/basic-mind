from cortex_l2 import *
import numpy as np

params = [0.005, 0.6, 0, 0.01, 0]
grid = [
    [50, r, u, safe, 8, 0.002, 1, 0.48, 0.97]
    for r, u, safe in [
        (0.02, 0.001, 0.16),
        (0.08, 0.002, 0.12),
        (0.16, 0.004, 0.1),
        (0.3, 0.006, 0.08),
    ]
]


@t.no_grad()
def run(seed, n, f):
    check_mode()
    assert seed in [1, 2] and n in [3, 4] and f in ["", "train"]
    B = 12
    net = load(seed)
    env = SoupEnv(seed, n, B, 600, f, 4)
    brain = Cortex(env.A, B, grid, [1] * 4)
    prev = t.zeros(4, B, n, device=D)
    s = env.s.view(4, B, n, 8)
    bank = Causal(net, s, [params] * 4)
    rows = []
    for i in range(600):
        goal = brain.target(i)
        prev, cost = plan(
            s,
            env.A,
            bank,
            goal[:, :, None],
            prev,
            t.randn(2, K, B, n, device=D) * 0.6,
            brain.lr,
            brain.lu,
        )
        x = env.x
        z = env.step(prev.flatten(0, 1)).view_as(s)
        cost += bank.update(s, env.actions[-1].view_as(prev), env.A, z, i, False)
        r = (reflex(z) >= 0.5).float()
        dx = (env.x - x).view(4, B)
        alarm, _ = brain.observe(i, dx, r, bank.mod, candidates(B), False)
        rows.append(
            t.stack(
                [
                    dx.mean(1) * 50,
                    r.mean((1, 2)),
                    alarm.mean(1),
                    brain.g.mean((1, 2)),
                    (
                        cost
                        + brain.peak
                        + sum(
                            a.abs().amax() for a in brain.state() + list(bank.state())
                        )
                    ).expand(4),
                ]
            )
        )
        s = z
    data = t.stack(rows)
    assert t.isfinite(data).all()
    check_mode()
    return (
        t.stack(
            [
                data[300:, 0].mean(0),
                data[300:, 1].mean(0),
                data[:, 2].sum(0),
                data[:, 3].amin(0),
            ]
        )
        .cpu()
        .numpy()
    )


if __name__ == "__main__":
    results = []
    for seed in [1, 2]:
        for n in [3, 4]:
            for f in ["", "train"]:
                x = run(seed, n, f)
                print(seed, n, f, x, flush=True)
                results.append(x)
    rows = np.stack(results)
    clean = rows[::2]
    ok = (
        (clean[:, 0].min(0) > 0.005)
        & (clean[:, 2].max(0) < 0.1)
        & (clean[:, 3].min(0) > 0.98)
    )
    score = np.where(ok, rows[:, 0].mean(0), -1)
    Path("dev.json").write_text(
        json.dumps(
            dict(
                grid=grid,
                rows=rows.tolist(),
                chosen=grid[score.argmax()] if ok.any() else None,
                calls=calls,
                peak=t.cuda.max_memory_reserved(),
            ),
            indent=2,
        )
    )
    assert ok.any()

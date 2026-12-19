from cortex_l2 import *
import numpy as np

params = [0.005, 0.6, 0, 0.01, 0]
grid = [[w, s] for w in (40, 50) for s in (0.6, 1.0)]


@t.no_grad()
def run(seed, n, f):
    check_mode()
    assert seed in [1, 2] and n in [3, 4] and f in ["", "train"]
    B = 12
    net = load(seed)
    env = SoupEnv(seed, n, B, 300, f, 4)
    brain = Cortex(env.A, B, grid, [1] * 4)
    prev = t.zeros(4, B, n, device=D)
    s = env.s.view(4, B, n, 8)
    bank = Causal(net, s, [params] * 4)
    rows = []
    for i in range(300):
        goal = brain.target(i)
        prev, cost = plan(
            s, env.A, bank, goal[:, :, None], prev, t.randn(2, K, B, n, device=D) * 0.6
        )
        x = env.x
        z = env.step(prev.flatten(0, 1)).view_as(s)
        cost += bank.update(s, env.actions[-1].view_as(prev), env.A, z, i, False)
        r = (reflex(z) >= 0.5).float()
        dx = (env.x - x).view(4, B)
        alarm, _ = brain.observe(
            i, dx, r, (z[..., 0] - goal[0]).abs(), t.randn(B, 4, device=D), False
        )
        rows.append(
            t.stack([dx.mean(1) * 50, r.mean((1, 2)), alarm.mean(1), cost.expand(4)])
        )
        s = z
    data = t.stack(rows)
    assert t.isfinite(data).all()
    check_mode()
    return data[150:].mean(0)[:3].cpu().numpy()


if __name__ == "__main__":
    results = []
    for seed in [1, 2]:
        for n in [3, 4]:
            for f in ["", "train"]:
                x = run(seed, n, f)
                print(seed, n, f, x, flush=True)
                results.append(x)
    v, r, _ = np.mean(results, 0)
    Path("dev.json").write_text(
        json.dumps(
            dict(
                grid=grid,
                rows=np.stack(results).tolist(),
                chosen=grid[(v - 0.12 * r).argmax()],
            ),
            indent=2,
        )
    )

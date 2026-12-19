from slots_z import *
from soup_3d_m5 import Body
import json

names = ["Snake6", "Quad8"]
arms = ["GrowingSlots-Z", "WorkingMem-Z", "Frozen-Slots-Z", "StaticPrior-Z0"]
worlds = [(1, 0.8), (2.5, 0.8), (1, 0.04)]
worlds = worlds * 2 + [(2.5, 0.04)]
grid = [[a, b] for a in [0.25, 0.6, 1.0] for b in [0.08, 0.25]]
P = 180


def sensors(x):
    return T(x[..., :12].copy())


@t.no_grad()
def run(seed, name, hps, dev=False, noisy=False):
    net = load(seed)
    B = 4 if dev else 12
    L = len(hps)
    bodies = [
        Body(name, seed, 0 if dev else 505, 3000 + i).setup()
        for _ in hps
        for i in range(B)
    ]
    A = T(np.stack([b.A for b in bodies]))
    N = A.size(-1)
    bank = SlotBank(
        net, A, np.repeat(hps, B, axis=0), t.arange(B * L, device=D) < (0 if dev else B)
    )
    rng = np.random.default_rng([seed, N, 94])
    fake = np.random.default_rng(497)
    prev = A[:, :, 0] * 0
    phi = T(np.arange(N) * 1.2)
    goal = 0.78 * t.sin(T(np.arange(7 * P + 6))[:, None] * 0.19 + phi) + 0.16 * t.cos(
        T(np.arange(7 * P + 6))[:, None] * 0.37 - phi
    )
    logs = []

    def sense(x):
        x = np.stack(x)
        if noisy:
            x = np.concatenate([x, fake.normal(size=x[..., :1].shape).astype("f")], -1)
        return sensors(x)

    for i in range(230 if dev else P * 7):
        if i % P == 0:
            for j, b in enumerate(bodies):
                r = i // P
                b.switch(*worlds[r + int(dev and r == 1 and j % 2)])
            S, Q = zip(*(b.obs() for b in bodies))
        s, R = sense(S), T(np.stack(Q))
        z = bank.z.clone()
        if not dev:
            z[-B:] = 0
        noise = T(rng.standard_normal((2, B, 24, N), dtype="f")).repeat(1, L, 1, 1)
        prev, cost = plan(net, s, R, A, z, prev, goal[i : i + 5], noise)
        a = shell(s, prev)
        pred, h = net(s, a, A, R, z)
        S, Q, d = zip(*(b.step(u) for b, u in zip(bodies, a.cpu().numpy())))
        y = sense(S)
        state = bank.observe(s, a, R, y)
        logs.append(
            dict(
                s=s,
                R=R,
                a=a,
                y=y,
                goal=goal[i].expand_as(a),
                z=z,
                pred=pred,
                h=h,
                state=state,
                depth=T(np.array(d)),
                cost=cost,
            )
        )
    out = {k: t.stack([l[k] for l in logs]).cpu().numpy() for k in logs[0]}
    out["A"] = A.cpu().numpy()
    assert all(np.isfinite(v).all() for v in out.values())
    assert out["depth"].max() < 0.026
    return out


def dev_run():
    scores = []
    for seed in [1, 2]:
        for name in names:
            f = run(seed, name, grid, True)
            err = (f["pred"] - f["y"])[P:, ..., :11]
            scores.append(np.sqrt((err.reshape(50, len(grid), -1) ** 2).mean((0, 2))))
            print(seed, name, scores[-1], f["depth"].max(), flush=True)
    Path("dev/grid.json").write_text(
        json.dumps(
            dict(
                grid=grid,
                scores=np.array(scores).tolist(),
                winner=grid[np.mean(scores, 0).argmin()],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    dev_run()

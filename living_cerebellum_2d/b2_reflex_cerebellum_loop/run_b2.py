from controllers import *
import numpy as np
import time

grid = [[0.02, 0.001], [0.1, 0.005], [0.4, 0.01]]
pd = [[1, 0.18], [2, 0.35], [4, 0.6]]
lr = [0.5, 2, 8]
orig = t.autograd.grad
calls = 0


def guard(*args, **kwargs):
    global calls
    assert sys._getframe(1).f_code is gradient.__code__ and args[1].is_leaf
    calls += 1
    return orig(*args, **kwargs)


def ban(*a, **kw):
    raise RuntimeError("backward")


t.autograd.grad = guard
t.autograd.backward = t.Tensor.backward = ban


@t.no_grad()
def episode(seed, n, world, f="", cfg=None):
    dev = cfg is None
    net = load(seed)
    weights = [p.clone() for p in net.parameters()]

    def tensor(x):
        return t.tensor(x, device=D, dtype=t.float32)

    nh, ng, npd = (3, 9, 3) if dev else (6, 1, 1)
    hp = tensor(grid if dev else [cfg["hp"]]).view(-1, 2, 1, 1, 1, 1)
    rates = tensor(lr * 3 if dev else [cfg["lr"]]).view(-1, 1, 1, 1)
    gains = tensor(pd if dev else [cfg["pd"]]).view(-1, 2, 1, 1)
    B = 8 if dev else 32
    T = 80 if dev else 240
    count = 2 * (nh + ng + npd) + int(not dev)
    env = SoupEnv(world, n, B, T, f, count, 0 if dev else B)
    A = env.A
    phase = t.rand(B, n, device=D) * 6.283185
    speed = t.rand(B, n, device=D) * 0.055 + 0.045
    targets = 1.65 * (phase + speed * t.arange(T + 7, device=D)[:, None, None]).sin()

    def shaped(x):
        return x.reshape(count, B, n, -1)

    def pairs(x, k):
        return x[: 2 * k].reshape(k, 2, *x.shape[1:])

    bank = Bank(net, pairs(shaped(env.s), nh), dev)
    prev = t.zeros(count, B, n, device=D)
    logs = []
    audit = []
    trace = []
    start = calls
    for i in range(T):
        s = shaped(env.s)
        goal = targets[i + 1 : i + 7]
        u, cost = plan(pairs(s, nh), A, bank, goal, hp, pairs(prev, nh))
        j = 2 * nh
        a = gradient(
            net,
            pairs(s[j:], ng),
            A,
            goal[0],
            hp.squeeze(-1).repeat_interleave(3 if dev else 1, 0),
            pairs(prev[j:], ng),
            rates,
        )
        j += 2 * ng
        d = pairs(s[j:], npd)
        posture = (
            gains[:, 0] * (goal[0] - d[:, 0, ..., 0]) - gains[:, 1] * d[:, 0, ..., 1]
        ).clamp(-1, 1)
        wave = (t.arange(n, device=D) * 1.2 + i * 0.16).sin().expand_as(posture)
        base = t.stack([posture, wave], 1).flatten(0, 1)
        if not dev:
            q = s[-1]
            base = t.cat(
                [
                    base,
                    (
                        gains[:, 0] * (goal[0] - q[..., 0]) - gains[:, 1] * q[..., 1]
                    ).clamp(-1, 1),
                ]
            )
        prev = t.cat([u.flatten(0, 1), a.flatten(0, 1), base])
        x = env.x
        z = shaped(env.step(prev.flatten(0, 1)))
        act = env.actions[-1].view_as(prev)
        bank.update(pairs(s, nh), pairs(act, nh), A, pairs(z, nh), i)
        vel = ((env.m * env.s[..., 4]).sum(1) / env.m.sum(1)).view(count, B)
        err = (z[..., 0] - goal[0]).square().mean(-1)
        err[1::2] = (vel[1::2] - 0.35).square()
        fire = (reflex(z) >= 0.5).float().mean(-1)
        cur = (z[..., 7].abs() / 0.72 - 1).relu().mean(-1)
        ang = (z[..., 0].abs() / 1.5 - 1).relu().mean(-1)
        logs.append(t.stack([err, fire, vel, (env.x - x).view(count, B), cur, ang], -1))
        audit.append(
            t.stack(
                [
                    cost,
                    z.abs().max(),
                    act.abs().max(),
                    env.E[-1].abs().max(),
                    prev.abs().max(),
                ]
            )
        )
        if not dev:
            M = bank.nl
            if i == 119:
                w = M.W[2].clone()
                b = M.b[2].clone()
            if i < 120:
                trace.append(
                    t.stack(
                        [
                            (z[4:6] - z[6:8]).abs().max(),
                            (M.W[1] - M.W[2]).abs().max(),
                            (prev[4:6] - prev[6:8]).abs().max(),
                        ]
                    )
                )
            else:
                trace.append(
                    t.stack(
                        [
                            (M.W[2] - w).abs().max(),
                            (M.b[2] - b).abs().max(),
                            (M.W[1] - w).abs().max(),
                        ]
                    )
                )
    data = t.stack(logs).cpu().numpy()
    assert np.isfinite(data).all() and t.isfinite(t.stack(audit)).all()
    assert calls - start == T and all(
        not p.requires_grad and p.grad is None and t.equal(p, v)
        for p, v in zip(net.parameters(), weights)
    )
    if dev:
        return (data[..., 0] + 0.1 * data[..., 1]).mean((0, 2)).reshape(-1, 2).mean(1)
    tr = t.stack(trace).cpu().numpy()
    assert not tr[:120].any() and not tr[120:, :2].any() and tr[-1, 2] > 0, tr.max(0)
    return data, tr


def calibrate():
    a = np.array([episode(i, 3, i) for i in [1, 2]])
    scores = a.mean(0)
    h = int(scores[:3].argmin())
    return dict(
        hp=grid[h],
        pd=pd[scores[-3:].argmin()],
        lr=lr[scores[3 + h * 3 : 6 + h * 3].argmin()],
        scores=a.tolist(),
    )


if __name__ == "__main__" and "dev" in sys.argv:
    print(json.dumps(calibrate()))

suites = {
    "InDist": [2, 3, 4],
    "Scale": [6, 8, 10],
    "Topo": [5, 7],
    **{f: [3, 6] for f in faults},
}


def cases():
    for seed in range(31, 36):
        for j, (suite, ns) in enumerate(suites.items()):
            for n in ns:
                yield seed, suite, n, 820000 + seed * 1000 + j * 20 + n


def formal():
    cfg = json.load(open("frozen.json"))
    for path, h in cfg["sha"].items():
        assert sha(path) == h
    for seed, suite, n, world in cases():
        path = Path(f"raw/{seed}_{suite}_{n}.npz")
        if path.exists():
            continue
        start = time.time()
        data, tr = episode(seed, n, world, suite if suite in faults else "", cfg)
        peak = t.cuda.max_memory_reserved()
        assert peak < 2400000000
        np.savez(
            "raw/tmp.npz",
            metrics=data,
            freeze=tr,
            peak=peak,
            world=world,
            grad=240,
            backward=0,
            mpc_grad=0,
            param_grad=0,
            lock=sha("frozen.json"),
        )
        Path("raw/tmp.npz").replace(path)
        print(path, peak, time.time() - start, flush=True)


if __name__ == "__main__" and "formal" in sys.argv:
    formal()

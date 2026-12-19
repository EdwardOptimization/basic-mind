from controllers import *
import numpy as np
import time

B2 = Path("../b2_reflex_cerebellum_loop")
t.set_grad_enabled(False)
calls = dict(grad=0, backward=0)


def forbid(name):
    def fail(*a, **kw):
        calls[name] += 1
        raise RuntimeError(name)

    return fail


t.autograd.grad = forbid("grad")
t.Tensor.backward = t.autograd.backward = forbid("backward")
grid = [
    [b, h, s, d, k]
    for b, h in [(0.005, 0.6), (0.02, 1.2)]
    for s in [0.12, 0.45]
    for d in [0.01, 0.05]
    for k in [0, 1]
]


def cases():
    for seed in range(31, 36):
        for j, (suite, ns) in enumerate(
            json.load(open("frozen.json"))["suites"].items()
        ):
            for n in ns:
                yield seed, suite, n, 820000 + seed * 1000 + j * 20 + n


@t.no_grad()
def episode(seed, n, world, f, params=None):
    dev = params is None
    assert (
        not t.is_grad_enabled()
        and t.are_deterministic_algorithms_enabled()
        and not t.backends.cuda.matmul.allow_tf32
        and not t.backends.cudnn.allow_tf32
    )
    if dev:
        assert seed in (1, 2) and n == 3 and f in ("", "train")
    net = load(seed)
    weights = [p.clone() for p in net.parameters()]
    B, T = (8, 160) if dev else (32, 240)
    configs = grid if dev else [params, params[:2] + [0] + params[3:], params]
    count = len(configs) if dev else 19
    env = SoupEnv(world, n, B, T, f, count)
    A = env.A
    hit = env.it.gi_frame.f_locals["gen"].gi_frame.f_locals["hit"][:B].clone()
    phase = t.rand(B, n, device=D) * 6.283185
    speed = t.rand(B, n, device=D) * 0.055 + 0.045
    targets = 1.65 * (phase + speed * t.arange(T + 7, device=D)[:, None, None]).sin()
    rng = t.Generator(device=D).manual_seed(world + 9000000)

    def shaped(v):
        return v.view(count, B, n, -1)

    def pair(v):
        return v[:12].reshape(6, 2, *v.shape[1:])

    start = 0 if dev else 12
    sl = slice(start, start + len(configs))
    bank = Causal(net, shaped(env.s)[sl], configs)
    if not dev:
        ref = Bank(net, pair(shaped(env.s)), False)
    hp = t.tensor([0.4, 0.01], device=D).view(1, 2, 1, 1, 1, 1)
    prev = t.zeros(count, B, n, device=D)
    logs = []
    diag = []
    checks = []
    trace = []
    whole = []
    for i in range(T):
        s = shaped(env.s)
        goal = targets[i + 1 : i + 7]
        knots = t.randn(2, 1, 2, K, B, n, device=D) * 0.6
        u, cost = plan(s[sl], A, bank, goal, prev[sl], knots[:, 0, 0])
        freeze = not dev and i >= 120
        noise = t.randn(B, n, device=D, generator=rng)
        probe = bank.sigma * bank.mod * noise
        if freeze:
            probe[-1].zero_()
        cmd = (u + probe).clamp(-1, 1)
        if dev:
            prev = cmd
        else:
            v, c = baseline(pair(s), A, ref, goal, hp, pair(prev), knots)
            cost = cost + c
            prev[:12] = v.flatten(0, 1)
            prev[sl] = cmd
            prev[16] = (2 * (goal[0] - s[16, ..., 0]) - 0.35 * s[16, ..., 1]).clamp(
                -1, 1
            )
        z = shaped(env.step(prev.flatten(0, 1)))
        a = env.actions[-1].view_as(prev)
        cost = cost + bank.update(s[sl], a[sl], A, z[sl], i, freeze)
        err = (z[..., 0] - goal[0]).square()
        fire = (reflex(z) >= 0.5).float()
        if dev:
            logs.append(
                t.stack(
                    [
                        err.mean((1, 2)),
                        fire.mean((1, 2)),
                        (bank.alpha - 1).abs().mean((1, 2)),
                        (bank.alpha < 0).float().mean((1, 2)),
                    ]
                )
            )
        else:
            ref.update(pair(s), pair(a), A, pair(z), i)
            idx = [12, 13, 14, 16, 0, 2, 4, 8]
            logs.append(t.stack([err, fire, (z[..., 7].abs() >= 0.72).float()])[:, idx])
            whole.append(t.stack([err.mean(-1), fire.mean(-1)])[:, idx[3:]])
            diag.append(t.stack([bank.alpha, bank.beta, bank.mod, probe]))
            if i == 119:
                snap = [x[-1].clone() for x in bank.state()]
            pairs = (
                [(x[-1], w) for x, w in zip(bank.state(), snap)]
                if freeze
                else [
                    (x[0], x[-1])
                    for x in (*bank.state(), s[sl], cmd, a[sl], z[sl], probe)
                ]
            )
            trace.append(
                t.stack(
                    [
                        (
                            x.contiguous().view(t.uint8) != y.contiguous().view(t.uint8)
                        ).any()
                        for x, y in pairs
                    ]
                ).any()
            )
        checks.append(
            t.stack(
                [
                    cost,
                    z.abs().amax(),
                    a.abs().amax(),
                    prev.abs().amax(),
                    env.E[-1].abs().amax(),
                    *(x.abs().amax() for x in bank.state()),
                ]
            )
        )
    data = t.stack(logs).cpu().numpy()
    assert (
        np.isfinite(data).all()
        and t.isfinite(t.stack(checks)).all()
        and not any(calls.values())
    )
    assert all(
        p.dtype == t.float32
        and not p.requires_grad
        and p.grad is None
        and t.equal(p, w)
        for p, w in zip(net.parameters(), weights)
    )
    if dev:
        return data.mean(0)
    assert not t.stack(trace).any()
    return dict(
        metrics=data,
        diag=t.stack(diag).cpu().numpy(),
        hit=hit.cpu().numpy(),
        whole=t.stack(whole).cpu().numpy(),
        freeze=t.stack(trace).cpu().numpy(),
        bounds=t.stack(checks).cpu().numpy(),
        targets=targets.cpu().numpy(),
        **calls,
    )


def calibrate():
    assert not Path("frozen.json").exists()
    scores = np.array([episode(i, 3, i, f) for i in (1, 2) for f in ("", "train")])
    mse, rate, drift, flip = scores.mean(0)
    loss = mse + 0.1 * rate + 0.05 * drift + flip
    Path("dev.json").write_text(
        json.dumps(
            dict(
                grid=grid,
                scores=scores.tolist(),
                loss=loss.tolist(),
                best=grid[loss.argmin()],
            ),
            indent=2,
        )
    )
    print(grid[loss.argmin()], scores.mean(0))


if __name__ == "__main__" and sys.argv[1] == "dev":
    calibrate()


def validate():
    cfg = json.load(open("frozen.json"))
    for p, h in cfg["sha"].items():
        assert sha(p) == h, p
    return cfg


def reference(path, world):
    hashes = {
        p: h
        for h, p in (
            line.split() for line in (B2 / "checksums.sha256").read_text().splitlines()
        )
    }
    assert hashes[str(path)] == sha(B2 / path)
    with np.load(B2 / path) as d:
        assert (
            d["world"] == world
            and d["lock"] == sha(B2 / "frozen.json")
            and d["mpc_grad"] == 0
        )
        return d["metrics"][:, [14, 0, 2, 4, 8], :, :2].transpose(0, 3, 1, 2)


def formal():
    cfg = validate()
    for seed, suite, n, world in cases():
        path = Path(f"raw/{seed}_{suite}_{n}.npz")
        if path.exists():
            continue
        start = time.time()
        d = episode(seed, n, world, suite if suite in faults else "", cfg["params"])
        peak = t.cuda.max_memory_reserved()
        assert peak < 3e9
        old = reference(path, world)
        assert np.array_equal(old, d["whole"]), np.abs(old - d["whole"]).max((0, 1, 3))
        np.savez("raw/tmp.npz", **d, peak=peak, world=world, lock=sha("frozen.json"))
        Path("raw/tmp.npz").replace(path)
        print(path, peak, time.time() - start, flush=True)


if __name__ == "__main__" and sys.argv[1] == "formal":
    formal()

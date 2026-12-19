import os, time

os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_CACHE_DISABLE="1", TMPDIR=os.getcwd()
)
from l1 import *
from egocortex_3d import Cortex, sensor
from slots_m4 import Bank

B = 12
counts = dict(backward=0, grad=0, nonfinite=0)


def forbid(key):
    def fail(*a, **kw):
        counts[key] += 1
        raise RuntimeError(key)

    return fail


def init(seed):
    assert not t.is_grad_enabled() and "5080" in t.cuda.get_device_name()
    t.Tensor.backward = t.autograd.backward = forbid("backward")
    t.autograd.grad = forbid("grad")
    net = Net().to(D)
    net.load_state_dict(
        t.load(checked(f"raw/{seed}_SymNorm3D.pt"), map_location=D, weights_only=True)
    )
    net.requires_grad_(False)
    assert sum(p.numel() for p in net.parameters() if p.dtype == t.float32) == 17902
    return net.eval()


names4 = ["Snake6", "Quad8"]
arms = [
    "EgoNav-Full",
    "OpenLoop-NoSteer",
    "StaticStanding",
    "PD-EgoNav",
    "EgoNav-Slots",
    "EgoNav-FrozenSlots",
    "EgoNav-WorkingOnly",
    "EgoNav-StaticPrior",
]


def pack(worlds):
    s, R = map(np.stack, zip(*(w.obs() for w in worlds)))
    root = np.stack([w.d.xmat[1].reshape(3, 3) for w in worlds])
    return T(s), T(root[:, None].transpose(0, 1, 3, 2) @ R)


def waypoint(p, h, side):
    return p + 0.65 * (
        0.5 * h + 0.866025403784 * side[:, None] * np.column_stack((-h[:, 1], h[:, 0]))
    ) / np.maximum(1e-12, np.linalg.norm(h, axis=1, keepdims=True))


@t.no_grad()
def run(seed, name, B=12, L=1000):
    start = time.time()
    net = init(seed if seed >= 31 else 1)
    worlds = [World(name, seed, k) for j in arms for k in range(B)]
    A = T(np.stack([w.A for w in worlds]))
    n = A.size(-1)
    gen = t.Generator(device=D).manual_seed(100 * seed + n)
    s, R = pack(worlds)
    c = Causal(s, net)
    order = np.tile([[1, 1], [-1, -1], [1, -1], [-1, 1]], (2 * B, 1))
    j = np.arange(len(worlds)) // B
    cortex = Cortex(worlds[0].geometry(), order, j != 1)
    banks = [Bank(n, k < B) for k in range(2 * B)]

    def pose():
        return list(map(np.stack, zip(*(w.pose() for w in worlds))))

    p, h, up = pose()
    side = np.tile((-1.0) ** np.arange(B), 8)
    target = waypoint(p, h, side)
    log = []
    for i in range(L):
        if i and i % 250 == 0:
            for w in worlds[4 * B :]:
                w.switch((i // 250) % 2)
            # keep last causal readings through switch; no privileged actuator refresh
        e, d = sensor(p, h, target)
        risk = red(s).mean(1).cpu().numpy()
        goal = cortex.step(e, d, risk, np.maximum(0, 1 - up))
        choices = cortex.choice.copy()
        noise = t.randn(2, B, 8, n, device=D, generator=gen).repeat(1, 8, 1, 1)
        a, pd, peak = plan(s, A, R, T(goal), T(up), noise, c)
        a[j == 2] = 0
        a[j == 3] = pd[j == 3]
        u = a.cpu().numpy()
        depths = np.array([w.move(v) for w, v in zip(worlds, u)])
        z, Q = pack(worlds)
        c.update(s, a, A, R, z, i, 7 * B)
        assert t.isfinite(
            peak + sum(v.abs().amax() for v in (*c.state(), z, Q, a))
        ).item()
        alpha, beta = [v.cpu().numpy() for v in c.state()[:2]]
        torque = z[..., 12].cpu().numpy()
        fast = t.cat([v[4 * B : 6 * B].flatten(1) for v in c.state()], 1).cpu().numpy()
        dig = []
        slots = []
        for k, b in enumerate(banks):
            l = k + 4 * B
            dig.append(
                hashlib.sha256(
                    b"".join(
                        v.tobytes()
                        for v in [
                            fast[k],
                            choices[l],
                            goal[l],
                            u[l],
                            worlds[l].d.qpos,
                            worlds[l].d.qvel,
                            cortex.scores[l],
                            b.key,
                        ]
                    )
                ).digest()
            )
            b.observe(u[l], torque[l], alpha[l], beta[l], cortex.choice[l], i >= 160)
            slots.append([len(b.slots), b.active])
        c.alpha.copy_(T(alpha))
        c.beta.copy_(T(beta))
        p2, h2, up2 = pose()
        dist = np.linalg.norm(target - p2, axis=1)
        hit = dist <= 0.18
        log.append(
            (
                p,
                h,
                target.copy(),
                p2,
                up2,
                u,
                depths,
                red(z).cpu().numpy(),
                choices,
                np.array(slots),
                np.array(dig, "V32"),
                e,
                d,
                goal,
                torque,
            )
        )
        side[hit] *= -1
        target[hit] = waypoint(p2[hit], h2[hit], side[hit])
        s, R, p, h, up = z, Q, p2, h2, up2
    data = dict(
        zip(
            "p h target end up u depth red choices slots digest e d goal torque".split(),
            map(np.stack, zip(*log)),
        )
    )
    data.update(
        hitidx=np.stack([w.hit for w in worlds]),
        initial=np.array([w.start for w in worlds]),
    )
    print(
        seed,
        name,
        round(time.time() - start, 2),
        data["depth"].max(),
        t.cuda.max_memory_reserved(),
        flush=True,
    )
    return data


if __name__ == "__main__":
    if "pilot" in sys.argv:
        for name in names4:
            np.savez("pilot" + name, **run(1, name, 4, 500))
    else:
        for f, d in json.load(open("frozen.json")).items():
            assert sha(f) == d
        for seed in range(31, 36):
            for name in names4:
                data = run(seed, name)
                assert data["depth"].max() < 0.026
                np.savez(f"raw/{seed}_{name}", **data)
        Path("results/audit.json").write_text(
            json.dumps(
                dict(
                    **counts,
                    device=t.cuda.get_device_name(),
                    reserved=t.cuda.max_memory_reserved(),
                    q=q,
                )
            )
        )

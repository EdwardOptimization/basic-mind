from planner_mppi import *
from soup_3d_m6b import *
import time

names = ["Snake6", "Quad8", "Hex12", "Alien5"]
arms = [
    "Imagined-Root-Full",
    "Online-RLS-Root",
    "Random-Spline-Reflex",
    "Zero-Action-Stand",
    "Frozen-Causal-Root",
    "StaticPrior-Root",
]


def guard(*args, **kw):
    raise RuntimeError("forbidden")


t.Tensor.backward = t.autograd.backward = t.autograd.grad = guard


def prior(seed):
    assert "5080" in t.cuda.get_device_name() and not t.is_grad_enabled()
    assert json.loads(checked("physics.json").read_text())["q"] == q
    net = Net().to(D)
    net.load_state_dict(
        t.load(
            Path("dev" if seed < 3 else "raw") / f"{seed}_SymNorm3DRoot.pt",
            weights_only=True,
            map_location=D,
        )
    )
    assert sum(p.numel() for p in net.parameters()) == 17934
    return net.requires_grad_(False).eval()


def ego(rot, root, delta):
    x = root[:, :2, 0]
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    basis = np.zeros_like(root)
    basis[:, 0, :2] = x
    basis[:, 1, :2] = x[:, ::-1] * [-1, 1]
    basis[:, 2, 2] = 1
    d = delta / np.maximum(1e-12, np.linalg.norm(delta, axis=1, keepdims=True))
    return basis[:, None] @ rot, basis[:, :, :2] @ d[..., None]


def pack(ws):
    s, r = map(np.stack, zip(*(w.obs() for w in ws)))
    return (
        s,
        r,
        np.array([w.d.xmat[1].reshape(3, 3) for w in ws]),
        np.array([w.d.subtree_com[1, :2] for w in ws]),
    )


@t.no_grad()
def run(seed, name, kind="A", arm=0, horizon=H, dev=False):
    start = time.monotonic()
    B = 4 if dev else 12
    group = 1 if kind == "A" else 3
    L = 600 if kind == "A" else 700
    split = 0 if dev else 6
    net = prior(seed)
    ws = [Body(name, seed, split, i) for _ in range(group) for i in range(B)]
    rng = np.random.default_rng([seed, split, 77])
    angle = rng.uniform(-np.pi / 3, np.pi / 3, B)
    state, rot, root, xy = pack(ws)
    target = xy + 1.2 * np.tile(np.stack([np.cos(angle), np.sin(angle)], 1), (group, 1))
    n = ws[0].m.nu
    A = T(ws[0].A)
    s = T(state)
    R = T(rot)
    direction = T(root[:, :, 0].copy())
    mean = s.new_zeros(len(ws), H, n)
    prev = t.zeros_like(s[..., 0])
    noise = s.new_zeros(len(ws), 2, C, K, n)
    model = (
        RLS(s, json.loads(checked("dev.json").read_text())[0][1:])
        if arm == 1
        else Causal(s, net)
    )

    def policy():
        path = plan(
            model, s, R, A, direction, prev, mean, noise, arm == 1, arm == 2, horizon
        )
        return path, pad(shell(s[:, 1:], path[:, 0]))

    if arm != 3:
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):
                policy()
        t.cuda.current_stream().wait_stream(stream)
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            path, cmd = policy()
    records = []
    j = np.zeros(B, int)
    hashes = []
    for i in range(L):
        if i == 300 and group == 3:
            rms = np.sqrt(np.mean(np.stack([r[0][:B] for r in records]) ** 2, 0))
            j = np.array(
                [
                    np.random.default_rng([seed, split, 78, k]).choice(
                        np.flatnonzero(row >= np.median(row))
                    )
                    for k, row in enumerate(rms)
                ]
            )
            for w, k in zip(ws, np.tile(j, group)):
                w.injure(kind, k)
        local, d = ego(rot, root, target - xy)
        R.copy_(T(local))
        direction.copy_(T(d[..., 0]))
        if arm != 3:
            noise.copy_(
                T(rng.standard_normal((B, 2, C, K, n), dtype="f")).repeat(
                    group, 1, 1, 1, 1
                )
            )
            graph.replay()
            mean[:, :-1].copy_(path[:, 1:])
            mean[:, -1].copy_(path[:, -1] * 0.75)
            prev.copy_(cmd)
            assert t.isfinite(path).all().item()
        u = prev[:, 1:].cpu().numpy()
        if group == 3:
            buf = b"".join(x[B : 2 * B].cpu().numpy().tobytes() for x in model.state())
            hashes.append(hashlib.sha256(buf).hexdigest())
            if i <= 300:
                assert buf == b"".join(
                    x[:B].cpu().numpy().tobytes() for x in model.state()
                )
        depths = np.array([w.tick(a) for w, a in zip(ws, u)])
        new, rot, root, pos = pack(ws)
        z = T(new)
        if arm == 1:
            model.update(s, prev, A, z)
        if arm == 0:
            model.update(s, prev, A, R, z, i, B if i >= 300 else min(2 * B, len(ws)))
        if group == 3 and i >= 300:
            assert buf == b"".join(
                x[B : 2 * B].cpu().numpy().tobytes() for x in model.state()
            )
        s.copy_(z)
        alpha = model.alpha[:, 1:].cpu().numpy() if arm == 0 else np.ones_like(u)
        records.append((u, pos, root, new, depths, alpha))
        xy = pos
    data = dict(
        zip(["u", "xy", "root", "s", "depth", "alpha"], map(np.stack, zip(*records)))
    )
    assert all(np.isfinite(x).all() for x in data.values())
    assert len(set(hashes[300:])) <= 1
    file = f"{'dev' if dev else 'raw'}/{seed}_{name}_{kind}_{arm}_{horizon}.npz"
    np.savez(
        file,
        **data,
        target=target,
        j=j,
        hashes=hashes,
        start=[w.start for w in ws],
        seconds=time.monotonic() - start,
        peak=t.cuda.max_memory_reserved(),
    )
    print(
        file,
        round(time.monotonic() - start, 2),
        np.round((1.2 - np.linalg.norm(target - xy, axis=1)) * 1000 / (L / 50), 2),
        data["depth"].max(),
        (data["root"][..., 2, 2] <= 0).mean(),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        for seed in (1, 2):
            for name in names:
                for h in (H, 1):
                    run(seed, name, horizon=h, dev=True)
    if sys.argv[1] == "formal":
        for file, digest in json.loads(Path("frozen.json").read_text()).items():
            assert sha(file) == digest
        seed = int(sys.argv[2])
        assert seed in range(31, 36)
        assert not list(Path("raw").glob(f"{seed}_*.npz"))
        for name in names:
            for arm in range(4):
                run(seed, name, arm=arm)
            if name in ["Quad8", "Alien5"]:
                for kind in ["flip", "lock"]:
                    run(seed, name, kind)

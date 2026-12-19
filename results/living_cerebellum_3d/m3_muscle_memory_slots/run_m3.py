from soup_3d_m3 import *
from slots_3d import SlotBank
from collections import deque


def evidence(c, s, a, A, R, z, banks):
    N = len(banks)
    K = max(len(b.slots) for b in banks) + 2
    states = [v[:N].cpu().numpy() for v in c.state()]
    tmp = Causal(s[:N].repeat(K, 1, 1), c.net)
    for q, (v, d) in enumerate(zip(states, tmp.state())):
        x = np.zeros((K, N, *v.shape[1:]), "f")
        if q == 0:
            x[0] = 1
        for j, b in enumerate(banks):
            for k, (st, _) in enumerate(b.slots):
                x[k + 1, j] = st[q]
            x[len(b.slots) + 1, j] = v[j]
        d.copy_(T(x.reshape(d.shape)))

    def expand(x):
        return x[:N].repeat(K, *([1] * (x.ndim - 1)))[:, None]

    pred, _ = tmp.pred(*map(expand, [s, a, A, R]))
    err = (pred - expand(z)).reshape(K, N, *z.shape[1:]).cpu().numpy()
    assert np.isfinite(err).all()
    return states, err


@t.no_grad()
def run(task, name, seed, net, B):
    crawl = task == "B"
    length = 250 if crawl else 150
    seq = [0, 1, 0, 1] if crawl else [0, 1, 2, 0, 1, 2, 3]
    rng = np.random.default_rng([seed, 708, int(crawl), zoo.index(name)])
    base = [World(name, seed, k, task) for k in range(B)]
    n = base[0].m.nu
    if crawl:
        idx, A, F = map(np.stack, zip(*(blind(b, rng) for b in base)))
        waves = np.stack([[wave(g, f, j) for j in range(8)] for g, f in zip(A, F)])
    else:
        idx = np.tile(np.arange(n), (B, 1))
        A = np.stack([b.A for b in base])
        phase = rng.uniform(0, 2 * np.pi, (B, n))
    bodies = [copy.deepcopy(b) for _ in range(4) for b in base]
    idx = np.tile(idx, (4, 1))
    rows = np.arange(4 * B)[:, None]
    G = T(np.tile(A, (4, 1, 1)))

    def pack(data):
        return [T(np.stack(x)[rows, idx]) for x in zip(*data)]

    s, R = pack([b.obs() for b in bodies])
    c = Causal(s, net)
    prev = t.zeros_like(s[..., 0])
    # Growing, Frozen, Working, Static
    banks = [SlotBank(j < B) for j in range(2 * B)]
    hist = [[] for b in bodies]
    order = np.tile(rng.permutation(B) % 2, 4)
    gen = t.Generator(device=D).manual_seed(seed * 10000 + n + int(crawl))
    X = np.array([b.x for b in bodies])
    log = []
    reds = []
    hashes = []
    start = time.time()
    warm = 350 if crawl else 0
    for i in range(warm + length * len(seq)):
        if i > warm and (i - warm) % length == 0:
            for b in bodies:
                b.switch(seq[(i - warm) // length])
        if crawl:
            if i % 50 == 0:
                ids = [choose(h, o) for h, o in zip(hist, order)]
                X0 = X
            for j, b in enumerate(banks):
                if b.gait is not None:
                    ids[j] = int(b.gait)
            goal = T(
                waves[np.arange(4 * B) % B, ids, i % 50 : i % 50 + 6]
                .transpose(1, 0, 2)
                .copy()
            )
        else:
            goal = T(
                np.tile(
                    0.86 * np.sin((i + np.arange(6))[:, None, None] * 0.115 + phase),
                    (1, 4, 1),
                )
            )
        noise = t.randn(2, 2, B, 32, n, generator=gen, device=D).repeat(1, 1, 4, 1, 1)
        inputs = (s, R, prev, goal, noise)
        if i < 3:
            prev, peak = plan(s, G, R, prev, goal, noise, c)
        else:
            if i == 3:
                fixed = [x.clone() for x in inputs]
                graph = t.cuda.CUDAGraph()
                with t.cuda.graph(graph):
                    out, peak = plan(fixed[0], G, *fixed[1:], c)
            for dst, src in zip(fixed, inputs):
                dst.copy_(src)
            graph.replay()
            prev = out
        cap = 0.62 if crawl else 0.48 if n == 6 else 0.72
        a = shell(s, prev).clamp(-cap, cap)
        u = a.cpu().numpy()
        motor = u[rows, idx.argsort(1)]
        z, Q = pack([b.step(v) for b, v in zip(bodies, motor)])
        xx = np.array([b.x for b in bodies])
        dx = xx - X
        X = xx
        states, errors = evidence(c, s, a, G, R, z, banks)
        c.update(s, a, G, R, z, i, 3 * B)
        assert t.isfinite(
            peak + sum(v.abs().amax() for v in (*c.state(), z, Q, a))
        ).item()
        obs1 = z.cpu().numpy()
        st = [v.cpu().numpy() for v in c.state()]
        active = []
        sizes = []
        dig = []
        for j, b in enumerate(banks):
            k = len(b.slots)
            work = [v[j] for v in st]
            if not k:
                h = hashlib.sha256()
                for x in [
                    obs1[j],
                    u[j],
                    motor[j],
                    bodies[j].d.qpos,
                    bodies[j].d.qvel,
                    errors[:2, j],
                    goal[:, j].cpu().numpy(),
                    *work,
                ]:
                    h.update(x.tobytes())
                dig.append(h.hexdigest())
            else:
                dig.append("")
            load = b.observe(
                u[j],
                obs1[j],
                errors[: k + 2, j],
                work,
                ids[j] if crawl else None,
                dx[j] if crawl else None,
            )
            if load is not None:
                for v, d in zip(
                    load if type(load) == list else [x[-1] for x in st], c.state()
                ):
                    d[j].copy_(T(v))
            active.append(b.active)
            sizes.append(len(b.slots))
        hashes.append(dig)
        rr = red(z).cpu().numpy()
        reds.append(rr)
        log.append(
            (
                motor,
                obs1[rows, idx.argsort(1)],
                goal[0].cpu().numpy()[rows, idx.argsort(1)],
                dx,
                active,
                sizes,
                ids.copy() if crawl else [-1] * len(X),
                [b.depth for b in bodies],
            )
        )
        if crawl and i % 50 == 49:
            penalty = np.maximum(0, np.mean(reds[-50:], (0, 2)) - 0.08) ** 2
            for h, j, y in zip(hist, ids, X - X0 - 300 * penalty):
                h.append((j, y))
        s, R = z, Q
    data = dict(
        zip("motor obs target dx active K gait depth".split(), map(np.stack, zip(*log)))
    )
    H = np.array(hashes).reshape(len(log), 2, B)
    assert ((H[:, 0] == "") | (H[:, 0] == H[:, 1])).all()
    print(
        seed,
        task,
        name,
        time.time() - start,
        data["depth"].max(),
        data["K"][warm + length - 1 :: length, :B].mean(1),
        data["dx"][warm:].reshape(len(seq), length, 4, B).mean((1, 3)) * 50,
        flush=True,
    )
    np.savez(
        ("dev/" if seed < 3 else "raw/") + f"{seed}_{task}_{name}",
        **data,
        hashes=H,
        hit=[b.flips for b in base],
        initial=[b.start for b in bodies],
        peak=t.cuda.max_memory_reserved(),
        **counts,
    )


@t.no_grad()
def main():
    dev = sys.argv[1] == "dev"
    if not dev:
        assert sys.argv[1] == "formal" and not list(Path("raw").iterdir())
        for f, v in json.load(open("frozen.json")).items():
            assert sha(f) == v
    for seed in [1, 2] if dev else range(31, 36):
        net = init(1 if dev else seed)
        for task, name in [("A", "Snake6"), ("A", "Quad8"), ("B", "Snake6")]:
            run(task, name, seed, net, 4 if dev else 12)


if __name__ == "__main__":
    main()

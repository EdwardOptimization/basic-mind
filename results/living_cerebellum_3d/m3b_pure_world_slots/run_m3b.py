from causal import *
from slots_kin import SlotBank

L = 180
SEQ = [0, 1, 2, 0, 1, 2, 3]
NAMES = ["Snake6", "Quad8"]
ARMS = ["GrowingSlots-Kin", "Frozen-Slots-Kin", "WorkingMem-Kin", "StaticPrior-NoZ"]


@t.no_grad()
def run(name, seed, net, B, folder):
    base = [World(name, seed, k, "A") for k in range(B)]
    n = base[0].m.nu
    rng = np.random.default_rng([seed, 708, 0, zoo.index(name)])
    phase = rng.uniform(0, 2 * np.pi, (B, n))
    if n == 8:
        phase[:, ::2] = phase[:, :1] + np.array([0, np.pi, 0, np.pi])
        phase[:, 1::2] = phase[:, :1] + np.array([1.0, 1.0, -1.0, -1.0])
    bodies = [copy.deepcopy(b) for _ in range(4) for b in base]
    G = T(np.stack([b.A for b in bodies]))

    def pack(data):
        return [T(np.stack(x)) for x in zip(*data)]

    s, R = pack([b.obs() for b in bodies])
    c = Causal(s, net)
    chosen = Causal(s, net)
    prev = t.zeros_like(s[..., 0])
    banks = [SlotBank(j < B) for j in range(2 * B)]
    gen = t.Generator(device=D).manual_seed(seed * 10000 + n)
    log = []
    start = time.time()
    cap = 0.40 if n == 6 else 0.40
    for i in range(L * 7):
        if i and i % L == 0:
            for b in bodies:
                b.switch(SEQ[i // L])
        goal = T(
            np.tile(
                (0.84 if n == 6 else 0.50)
                * np.sin((i + np.arange(6))[:, None, None] * (2 * np.pi / 60) + phase),
                (1, 4, 1),
            )
        )
        noise = t.randn(2, 2, B, 32, n, generator=gen, device=D).repeat(1, 1, 4, 1, 1)
        states = [x.cpu().numpy() for x in c.state()]
        selected = [v.copy() for v in states]
        act = []
        for j, b in enumerate(banks):
            k = b.active
            act.append(k)
            if k >= 0:
                for d, v in zip(
                    selected, b.slots[k - 1] if k else [v[-1] for v in states]
                ):
                    d[j] = v
        for d, v in zip(chosen.state(), selected):
            d.copy_(T(v))
        inputs = mask(s), R, prev, goal, noise
        if i < 3:
            prev, peak = plan(inputs[0], G, *inputs[1:], chosen)
        else:
            if i == 3:
                fixed = [x.clone() for x in inputs]
                graph = t.cuda.CUDAGraph()
                with t.cuda.graph(graph):
                    out, peak = plan(fixed[0], G, *fixed[1:], chosen)
            for dst, src in zip(fixed, inputs):
                dst.copy_(src)
            graph.replay()
            prev = out
        cmd = shell(mask(s), prev).clamp(-cap, cap)
        a = 0.65 * cmd + 0.35 * (a if i else 0)
        u = a.cpu().numpy()
        pred = chosen.pred(s[:, None], a[:, None], G[:, None], R[:, None])[0][:, 0]
        slow = net(mask(s), a, G, R)[0]
        aux = net(s, a, G, R)[0]
        errors = evidence(c, s, a, G, R, banks, states)
        z, Q = pack([b.step(v) for b, v in zip(bodies, u)])
        c.update(s, a, G, R, z, i, 3 * B)
        assert t.isfinite(
            peak + sum(v.abs().amax() for v in (*c.state(), z, Q, a, pred, slow, aux))
        ).item()
        obs = z.cpu().numpy()
        errors -= obs[None, : 2 * B, :, :11]
        st = [v.cpu().numpy() for v in c.state()]
        dig = []
        sizes = []
        for j, b in enumerate(banks):
            work = [v[j] for v in st]
            err = errors[: len(b.slots) + 2, j]
            h = hashlib.sha256()
            for x in [obs[j], u[j], bodies[j].d.qpos, bodies[j].d.qvel, err, *work]:
                h.update(x.tobytes())
            dig.append(h.digest())
            b.observe(err, work)
            sizes.append(len(b.slots))
        log.append(
            (
                u,
                obs,
                goal[0].cpu().numpy(),
                pred.cpu().numpy()[..., :11],
                act,
                sizes,
                dig,
                [b.samples for b in bodies],
                ((slow - z)[..., :11] ** 2).mean(1).cpu().numpy(),
                ((aux - z)[..., :11] ** 2).mean(1).cpu().numpy(),
                ((errors[:2, B : 2 * B]) ** 2).mean((2, 3)),
            )
        )
        s, R = z, Q
    data = dict(
        zip(
            "motor obs target pred active K hashes depth prior aux loss".split(),
            map(np.stack, zip(*log)),
        )
    )
    print(
        seed,
        name,
        time.time() - start,
        data["depth"].max(),
        data["K"][L - 1 :: L, :B].mean(1),
        flush=True,
    )
    np.savez(
        f"{folder}/{seed}_{name}",
        **data,
        hit=[b.flips for b in base],
        initial=[b.start for b in bodies],
        peak=t.cuda.max_memory_reserved(),
        **counts,
    )


def evidence(c, s, a, A, R, banks, states):
    N = len(banks)
    K = max(len(b.slots) for b in banks) + 2
    tmp = Causal(s[:N].repeat(K, 1, 1), c.net)
    for q, (v, d) in enumerate(zip(states, tmp.state())):
        x = np.zeros((K, N, *v.shape[1:]), "f")
        if q == 0:
            x[0] = 1
        for j, b in enumerate(banks):
            for k, st in enumerate(b.slots):
                x[k + 1, j] = st[q]
            x[len(b.slots) + 1, j] = v[j]
        d.copy_(T(x.reshape(d.shape)))

    def expand(x):
        return x[:N].repeat(K, *([1] * (x.ndim - 1)))[:, None]

    pred, _ = tmp.pred(*map(expand, [s, a, A, R]))
    return pred.reshape(K, N, *s.shape[1:])[..., :11].cpu().numpy().copy()


@t.no_grad()
def main():
    dev = sys.argv[1] == "dev"
    if not dev:
        assert sys.argv[1] == "formal" and not list(Path("raw").iterdir())
        for f, v in json.load(open("frozen.json")).items():
            assert sha(f) == v
    for seed in [1, 2] if dev else range(31, 36):
        net = init(1 if dev else seed)
        for name in NAMES:
            run(name, seed, net, 4 if dev else 12, "dev" if dev else "raw")


if __name__ == "__main__":
    main()

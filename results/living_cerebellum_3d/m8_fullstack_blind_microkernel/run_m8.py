import os, sys, time
from pathlib import Path

base = Path("../m6b_root_imagined_emergence")
sys.path.insert(0, str(base))
assert __debug__
from soup_3d_m8 import *
from model_root_3d import Net, D, red, q
from l1_microkernel import *
from l2_repertoire import *

t.set_grad_enabled(False)


def guard(*a, **kw):
    raise RuntimeError("grad")


t.Tensor.backward = t.autograd.backward = t.autograd.grad = guard
names = ["Quad8", "Hex12", "Alien5"]


def prior(seed):
    assert "RTX 5080" in t.cuda.get_device_name() and not t.is_grad_enabled()
    path = ("dev" if seed < 3 else "raw") + f"/{seed}_SymNorm3DRoot.pt"
    assert (
        sha(base / path) + "  " + path in Path("priors.sha256").read_text().splitlines()
    )
    net = Net().to(D)
    net.load_state_dict(t.load(base / path, map_location=D, weights_only=True))
    assert (
        sum(p.numel() for p in net.parameters()) == 17934
        and (base / path).stat().st_size <= 76800
    )
    assert all(p.dtype == t.float32 and t.isfinite(p).all() for p in net.parameters())
    return net.eval().requires_grad_(False)


def adjacency(tree):
    G = tree
    return (G[1:, 1:] + np.outer(G[1:, 0], G[0, 1:])) * (1 - np.eye(len(G) - 1))


def local(rot):
    x = rot[:, 0, :2, 0]
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    frame = np.zeros_like(rot[:, 0])
    frame[:, 0, :2] = x
    frame[:, 1, :2] = x[:, ::-1] * [-1, 1]
    frame[:, 2, 2] = 1
    return np.round(frame[:, None] @ rot, 10).astype("f")


def alarm(s):
    return (
        np.maximum.reduce(
            [abs(s[..., 0]) / 1.04, s[..., 11] / 0.65, abs(s[..., 12]) / 0.94]
        )
        > q
    )


def pose(ws):
    s, r = map(np.stack, zip(*(w.obs() for w in ws)))
    p = np.stack([w.d.subtree_com[1, :2] for w in ws])
    return s, local(r), p, np.arctan2(r[:, 0, 1, 0], r[:, 0, 0, 0])


def unit(a):
    return np.stack([np.cos(a), np.sin(a)], -1)


def ego(v, a):
    return np.round(
        np.stack([(v * unit(a)).sum(1), (v * unit(a + np.pi / 2)).sum(1)], 1), 9
    )


import copy

B = 12


def angles(rng):
    return (
        rng.uniform(60, 120, (B, 100))
        * np.pi
        / 180
        * rng.choice([-1, 1], (B, 1))
        * (-1.0) ** np.arange(100)
    )


from claiming_root import claim, route
from slots_m8 import SlotBank
import l2_repertoire as rep


def wiring(seed, split, n, b):
    r = np.random.default_rng([seed, split, n, 982])
    return np.stack([r.permutation(n) for _ in range(b)]), r.choice([-1, 1], (b, n))


def world(ws, a, p, h):
    return np.array([w.tick(u) for w, u in zip(ws, np.take_along_axis(a, p, 1) * h)])


def execute(seed, name, b, amp, tol, folder, review=False):
    split = 0 if seed < 3 else 9
    if split:
        assert (b, amp, tol) == tuple(json.loads(Path("config.json").read_text()))
        for f, h in json.loads(Path("frozen.json").read_text()).items():
            assert sha(f) == h
    rep.AMP = amp
    net = prior(seed)
    rng = np.random.default_rng([seed, split, 88])
    ws = [Body(name, seed, split, k) for k in range(b)]
    n = len(ws[0].obs()[0]) - 1
    P, S = wiring(seed, split, n, b)
    z, r, pos, yaw = pose(ws)
    obs = [z]
    rot = [r]
    cmd = []
    deps = []
    for _ in range(150):
        a = rng.uniform(-0.17, 0.17, (b, n)).astype("f")
        # symmetric channel attenuation until the wiring is known
        a *= np.clip(
            (1.06 - np.maximum(abs(z[:, 1:, 0]) / 1.04, z[:, 1:, 11] / 0.65).max(1) / q)
            / 0.12,
            0,
            1,
        )[:, None]
        deps.append(world(ws, a, P, S))
        z, r, pos, yaw = pose(ws)
        cmd.append(a)
        obs.append(z)
        rot.append(r)
    p, h, G = map(
        np.stack,
        zip(
            *(claim(*x) for x in zip(*(np.swapaxes(x, 0, 1) for x in (obs, rot, cmd))))
        ),
    )
    V = np.stack([modes(adjacency(g)) for g in G])
    data = dict(
        obs=obs,
        rot=rot,
        cmd=cmd,
        depth=deps,
        p=p,
        h=h,
        G=G,
        start=[w.start for w in ws],
    )

    def save(tag, d):
        path = Path(folder) / f"{seed}_{name}_{tag}.npz"
        assert all(np.isfinite(x).all() for x in d.values())
        if review:
            with np.load(path) as old:
                assert set(old.files) == set(d)
                for key, x in d.items():
                    assert old[key].tobytes() == np.asarray(x).tobytes(), (path, key)
        else:
            with path.open("xb") as f:
                np.savez(f, **d)
        print(path, np.max(d["depth"]), round(time.time() - start, 1), flush=True)

    save("C", data)
    draws = rng.standard_normal((TRIALS + 1, b, 2, 4), dtype="f")
    search = Search(draws[0])
    offsets = angles(rng)[:b]
    row = np.arange(b)
    for stage, length, count in [("E", 1550, 1), ("A", 1000, 4), ("B", 1600, 4)]:
        explore = stage == "E"
        injury = stage == "B"
        N = count * b
        size = N if stage != "A" else 3 * b
        if not explore:
            ws = ws[:b] + [copy.copy(w) for _ in range(3) for w in ws[:b]]
            for w in ws[b:]:
                w.d = copy.copy(w.d)
            bank = np.tile(search.bank, (4, 1))
            if not injury:
                bank[2 * b : 3 * b, :24] = draw(rng.standard_normal((b, 24), dtype="f"))
                bank[2 * b : 3 * b, 24] = rng.uniform(-np.pi, np.pi, b)
                hits = np.zeros(N, int)
                goal = np.tile(pos + 0.85 * unit(yaw + offsets[:, 0]), (4, 1))
            else:
                goal = np.tile(goal[:b], (4, 1))
                hits = np.tile(hits[:b], 4)
                x = np.tile(x[:b], (4, 1, 1))
                slots = [
                    None if b <= k < 2 * b else SlotBank(k < b, tol)
                    for k in range(3 * b)
                ]
            bank.flags.writeable = False
        state, rot, pos, yaw = pose(ws)
        initial = pos.copy()
        s, R = T(state[:size]), T(rot[:size])
        model = Causal(s, net)
        prev = s.new_zeros(size, n + 1)
        if not explore:
            for dst, src in zip(model.state(), fast):
                dst.copy_(src.repeat((size // b,) + (1,) * (src.ndim - 1)))
            prev.copy_(last.repeat(size // b, 1))
        A = T(np.tile(G, (size // b, 1, 1)))
        noise = s.new_zeros(size, C, 2, n)
        ref = s.new_zeros(size, H, n)
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):
                plan(model, s, R, A[:, None], ref, noise, prev)
        t.cuda.current_stream().wait_stream(stream)
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            out = plan(model, s, R, A[:, None], ref, noise, prev)
        records = []
        polarity = np.tile(S, (count, 1))
        reps = lambda arr: np.tile(arr, (count, 1))
        for i in range(length):
            if injury and i in (400, 800, 1200):
                if i == 400:
                    power = np.mean(np.stack([a[0][:b] for a in records]) ** 2, 0)
                    fault = np.array(
                        [rng.choice(u) for u in np.argsort(power)[:, n // 2 :]]
                    )
                polarity[np.arange(N), np.tile(fault, 4)] *= -1
            if explore:
                k, j = divmod(i, 60)
                x = search.x if k < TRIALS else select(search.bank, 0) * 0
                if j == 20:
                    inv = risk = 0
                if j == 40:
                    origin, angle = pos, yaw
            elif i % 20 == 0:
                v = ego(goal - pos, yaw)
                idx = choose(bank, np.arctan2(v[:, 1], v[:, 0]))
                if not injury:
                    idx[b : 2 * b] = 0
                x = (
                    select(bank, idx)
                    if not i and not injury
                    else 0.25 * x + 0.75 * select(bank, idx)
                )
            refs = np.stack(
                [
                    reference(np.tile(V, (size // b, 1, 1)), x[:size], i + d)
                    for d in range(1, H + 1)
                ],
                1,
            )
            ref.copy_(T(refs))
            noise.copy_(
                T(rng.standard_normal((b, C, 2, n), dtype="f")).repeat(
                    size // b, 1, 1, 1
                )
            )
            graph.replay()
            prev.copy_(out)
            u = np.zeros((N, n), "f")
            u[:size] = prev[:, 1:].cpu().numpy()
            a = route(u, reps(p), reps(h))
            dep = world(ws, a, reps(P), polarity)
            state, rot, new, heading = pose(ws)
            z = T(state[:size])
            model.update(
                s, prev, A, R, z, i + int(not explore), 3 * b if injury else size
            )
            s.copy_(z)
            R.copy_(T(rot[:size]))
            extra = ()
            if explore:
                if j == 20:
                    begin, beta = pos, yaw
                if j >= 20:
                    inv = inv + (state[:, 0, 4] >= 0) / 40
                    risk = risk + alarm(state[:, 1:]).mean(1) / 40
                if j == 59:
                    d = ego(new - origin, angle)
                    search.update(
                        k,
                        draws[k + 1],
                        ego(new - begin, beta),
                        wrap(heading - beta),
                        inv,
                        risk,
                        np.linalg.norm(ego(origin - begin, beta) - d, axis=1),
                        abs(wrap(2 * angle - heading - beta)),
                    )
            else:
                dist = np.linalg.norm(goal - new, axis=1)
                hit = dist <= 0.22
                extra = (
                    goal.copy(),
                    np.linalg.norm(goal - pos, axis=1) - dist,
                    hit,
                    idx,
                )
                hits += hit
                goal[hit] = new[hit] + 0.85 * unit(
                    heading[hit] + offsets[np.arange(N) % b, hits][hit]
                )
            if injury:
                st = t.stack(model.state()[:3], 1)[: 3 * b, :, 1:].cpu().numpy()
                before = np.array([len(v.entries) == 0 for v in slots[:b]])
                wmat = model.W.cpu().numpy()
                for arr in (st, wmat, u, state, rot, new, dep, *extra):
                    assert (
                        arr[:b][before].tobytes()
                        == arr[2 * b : 3 * b][before].tobytes()
                    )
                digest = np.array(
                    [
                        [
                            list(
                                hashlib.sha256(
                                    st[j].tobytes() + wmat[j].tobytes()
                                ).digest()
                            )
                            for j in range(start, start + b)
                        ]
                        for start in (0, 2 * b)
                    ],
                    dtype="u1",
                )
                changed = False
                for l, slot in enumerate(slots):
                    if slot is None:
                        continue
                    item = slot.observe(u[l], state[l, 1:, 12], st[l])
                    if item is not None:
                        st[l] = item
                        changed = True
                if changed:
                    for dst, src in zip(model.state(), st.transpose(1, 0, 2)):
                        dst[: 3 * b, 1:].copy_(T(src))
                K = np.array([len(v.entries) for v in slots[:b]])
                mask = K == 0
                for arr in (u, state, new, st, wmat):
                    assert arr[:b][mask].tobytes() == arr[2 * b : 3 * b][mask].tobytes()
                extra += (K, [v.active for v in slots[:b]], st[:, 0].copy(), digest)
            records.append((u, dep, state, new, heading, *extra))
            pos, yaw = new, heading
        fast = [v[:b].clone() for v in model.state()]
        last = prev[:b].clone()
        result = dict(
            zip(
                "u depth s xy yaw goal progress hit idx K active alpha digest".split(),
                map(np.stack, zip(*records)),
            )
        )
        result.update(
            initial=initial,
            bank=search.bank.copy(),
            metrics=search.metrics.copy(),
            offsets=offsets,
        )
        if not explore:
            result.update(deployed=bank)
        if injury:
            result.update(fault=fault)
        result.update(gpu=t.cuda.max_memory_reserved())
        save(stage, result)
        assert all(t.isfinite(v).all() for v in model.state()) and all(
            v.grad is None for v in net.parameters()
        )
        assert t.cuda.max_memory_reserved() < 2.5 * 2**30
        print(t.cuda.max_memory_reserved(), flush=True)
        del graph, out
        t.cuda.empty_cache()


start = time.time()
if __name__ == "__main__":
    if len(sys.argv) > 1:
        for seed in [1, 2]:
            for name in names:
                execute(
                    seed, name, 2, float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
                )
    else:
        for seed in range(31, 36):
            for name in names:
                execute(seed, name, *json.loads(Path("config.json").read_text()), "raw")

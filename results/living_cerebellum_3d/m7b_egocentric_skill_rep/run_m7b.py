import os, sys, time
from pathlib import Path

base = Path("../m6b_root_imagined_emergence")
sys.path.insert(0, str(base))
assert __debug__
from soup_3d_m7b import *
from model_root_3d import Net, D, red, q
from l1_cerebellum import *
from l2_repertoire import *

t.set_grad_enabled(False)


def guard(*a, **kw):
    raise RuntimeError("grad")


t.Tensor.backward = t.autograd.backward = t.autograd.grad = guard
names = ["Snake6", "Quad8", "Hex12", "Alien5"]
parts = ["Quad8", "Alien5"]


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
    G = tree + tree.T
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


@t.no_grad()
def execute(seed, name, folder):
    split = 0 if seed < 3 else 8
    if split:
        assert folder == "raw" and seed in range(31, 36)
        for path, h in json.loads(Path("frozen.json").read_text()).items():
            assert sha(path) == h
    net = prior(seed)
    rng = np.random.default_rng([seed, split, 77])
    draws = rng.standard_normal((TRIALS + 1, B, 2, 4), dtype="f")
    offsets = angles(rng)
    searches = [Search(draws[0]) for _ in range(2)]
    args = [(name, seed, split, k) for k in range(B)]
    ws = [Body(*arg) for arg in args * 2]
    V = modes(adjacency(ws[0].A))
    A = T(ws[0].A)
    n = len(V)
    for stage in ("E", "A", "B"):
        start = time.monotonic()
        explore = stage == "E"
        injury = stage == "B"
        if injury and name not in parts:
            break
        file = Path(folder) / f"{seed}_{name}_{stage}.npz"
        assert not file.exists()
        if not explore:
            if injury:
                offsets = angles(rng)
            random = draw(rng.standard_normal((B, 3, 2, 4), dtype="f")).reshape(B, 24)
            random = np.column_stack([random, rng.uniform(-np.pi, np.pi, B)]).astype(
                "f"
            )
            full, control = [v.bank for v in searches]
            bank = np.vstack(
                [full] * 4 if injury else [full, full, random, control, full]
            )
            bank.flags.writeable = False
            sources = [0] * 4 if injury else [0, 0, 0, 1, 0]
            ws = [Body(*arg) for arg in args * len(sources)]
            for w, src in zip(ws, [ends[j * B + k] for j in sources for k in range(B)]):
                w.d = copy.copy(src.d)
        N = len(ws)
        size = B if explore else 3 * B
        state, rot, pos, yaw = pose(ws)
        s, R = T(state[:size]), T(rot[:size])
        model = Causal(s, net)
        prev = s.new_zeros(size, n + 1)
        if not explore:
            for dst, src in zip(model.state(), fast):
                count = 2 if injury else 3
                dst[: count * B].copy_(src.repeat((count,) + (1,) * (src.ndim - 1)))
            prev.copy_(last.repeat(3, 1))
            hits = np.zeros(N, int)
            off = np.tile(offsets, (N // B, 1))
            goal = pos + unit(yaw + off[:, 0])
        noise = s.new_zeros(size, C, 2, n)
        ref = s.new_zeros(size, H, n)
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):
                plan(model, s, R, A, ref, noise, prev)
        t.cuda.current_stream().wait_stream(stream)
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            cmd = plan(model, s, R, A, ref, noise, prev)
        records = []
        digests = []
        fault = np.zeros(B, int)
        length = HOLD if explore else 700 if injury else 1000
        initial = pos.copy()
        for i in range(length):
            if injury and i == 200:
                fault = np.mean(np.stack([r[0][:B] for r in records]) ** 2, 0).argmax(1)
                for w, f in zip(ws, np.tile(fault, 4)):
                    w.injure("flip", f)
            if explore:
                k, j = divmod(i, WARM + 2 * PERIOD)
                x = np.vstack([v.x for v in searches])
                if j == WARM:
                    origin, angle = pos, yaw
                    inv = risk = 0
            elif i % PERIOD == 0:
                v = ego(goal - pos, yaw)
                idx = choose(bank, np.arctan2(v[:, 1], v[:, 0]))
                if not injury:
                    idx[B : 2 * B] = 0
                    idx[-B:] = 0
                x = select(bank, idx) if not i else 0.25 * x + 0.75 * select(bank, idx)
            refs = np.stack([reference(V, x, i + h) for h in range(1, H + 1)], 1)
            ref.copy_(T(refs[:size]))
            noise.copy_(
                T(rng.standard_normal((B, C, 2, n), dtype="f")).repeat(
                    size // B, 1, 1, 1
                )
            )
            graph.replay()
            prev.copy_(cmd)
            joints = T(state[size : size + B, 1:])
            action = shell(joints, pd(joints, T(refs[size : size + B, 0])))
            u = (
                t.cat(
                    [prev[:, 1:], action]
                    + ([t.zeros_like(action)] if stage == "A" else [])
                )
                .cpu()
                .numpy()
            )
            dep = np.array([w.tick(a) for w, a in zip(ws, u)])
            state, rot, new, heading = pose(ws)
            z = T(state[:size])
            model.update(
                s,
                prev,
                A,
                R,
                z,
                i + int(not explore),
                B if injury and i >= 200 else 2 * B if injury else size,
            )
            s.copy_(z)
            R.copy_(T(rot[:size]))
            upside = state[:, 0, 4] >= 0
            redline = alarm(state[:, 1:]).mean(1)
            if injury:
                digests.append(
                    [
                        hashlib.sha256(
                            b"".join(
                                tensor[k : k + B].cpu().numpy().tobytes()
                                for tensor in model.state()
                            )
                        ).hexdigest()
                        for k in (0, B)
                    ]
                )
            if explore:
                if j >= WARM:
                    inv = inv + upside / (2 * PERIOD)
                    risk = risk + redline / (2 * PERIOD)
                if j == WARM + PERIOD - 1:
                    mid, half = new, heading
                if j == WARM + 2 * PERIOD - 1:
                    measures = [
                        ego(new - origin, angle),
                        wrap(heading - angle).round(9),
                        inv,
                        risk,
                        np.linalg.norm(
                            ego(mid - origin, angle) - ego(new - mid, half), axis=1
                        ),
                        abs(wrap(2 * half - heading - angle)).round(9),
                    ]
                    for h, search in enumerate(searches):
                        search.update(
                            k, draws[k + 1], *[v[h * B : h * B + B] for v in measures]
                        )
                extra = ()
            else:
                dist = np.linalg.norm(goal - new, axis=1)
                hit = dist <= 0.22
                extra = (
                    goal.copy(),
                    np.linalg.norm(goal - pos, axis=1) - dist,
                    hit,
                    idx.copy(),
                )
                hits += hit
                goal[hit] = new[hit] + unit(heading[hit] + off[np.arange(N), hits][hit])
            records.append(
                (u, dep, state, new, heading, model.alpha[:, 1:].cpu().numpy(), *extra)
            )
            pos, yaw = new, heading
        data = dict(
            zip(
                "u depth s xy yaw alpha goal progress hit idx".split(),
                map(np.stack, zip(*records)),
            )
        )
        if explore:
            ends = ws
            fast = [v.clone() for v in model.state()]
            last = prev.clone()
            bank = np.vstack([v.bank for v in searches])
            data["metrics"] = np.vstack([v.metrics for v in searches])
        assert (
            all(np.isfinite(v).all() for v in data.values()) and not t.is_grad_enabled()
        )
        assert (
            data["depth"].max() < 0.026 and t.cuda.max_memory_reserved() < 2.5 * 2**30
        )
        np.savez(
            file,
            **data,
            initial=initial,
            bank=bank,
            hashes=digests,
            fault=fault,
            offsets=offsets,
            seconds=time.monotonic() - start,
            gpu=t.cuda.max_memory_reserved(),
        )
        print(file, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1] == "formal"
    for seed in map(int, sys.argv[2:]):
        for name in names:
            execute(seed, name, "raw")

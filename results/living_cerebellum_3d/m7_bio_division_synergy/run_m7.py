import os, sys, time
from pathlib import Path

base = Path("../m6b_root_imagined_emergence")
sys.path.insert(0, str(base))
from soup_3d_m7 import *
from model_root_3d import Net, D, red, q
from l1_cerebellum import *
from l2_synergy import *

t.set_grad_enabled(False)


def guard(*a, **kw):
    raise RuntimeError("grad")


t.Tensor.backward = t.autograd.backward = t.autograd.grad = guard
names = ["Snake6", "Quad8", "Hex12", "Alien5"]
parts = ["Quad8", "Alien5"]
hold = PERIOD * TRIALS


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


def pack(ws):
    s, r = map(np.stack, zip(*(w.obs() for w in ws)))
    return s, local(r), np.stack([w.d.subtree_com[1, :2] for w in ws])


def alarm(s):
    return (
        np.maximum.reduce(
            [abs(s[..., 0]) / 1.04, s[..., 11] / 0.65, abs(s[..., 12]) / 0.94]
        )
        > q
    )


@t.no_grad()
def run(seed, name):
    dev = seed < 3
    B = 2 if dev else 12
    split = 0 if dev else 7
    args = [(name, seed, split, i) for i in range(B)]
    ws = [Body(*a) for a in args * 4]
    net = prior(seed)
    rng = np.random.default_rng([seed, split, 77])
    angle = rng.uniform(-np.pi / 4, np.pi / 4, B)
    axis = np.stack([np.cos(angle), np.sin(angle)], 1)
    tree = ws[0].A
    A = T(tree)
    V = modes(adjacency(tree))
    n = len(V)
    draws = rng.standard_normal((TRIALS + 1, B, 2, 4), dtype="f")
    searches = [Search(adjacency(tree), draws[0]) for _ in range(2)]
    state, rot, pos = pack(ws)
    target = pos + 2 * np.tile(axis, (4, 1))
    for part in ("A", "B"):
        start = time.monotonic()
        if part == "B":
            if name not in parts:
                break
            # Replay control prefix into clones, including solver warm start.
            clones = [Body(*a) for a in args * 3]
            for controls in data["u"][:, :B]:
                for w, a in zip(clones, np.tile(controls, (3, 1))):
                    w.tick(a)
            ws = ws[:B] + clones
            state, rot, pos = pack(ws)
            assert all(
                np.array_equal(z, np.tile(z[:B], (4,) + (1,) * (z.ndim - 1)))
                for z in (state, rot, pos)
            )
            target = np.tile(target[:B], (4, 1))
            fast = [x[:B].clone() for x in model.state()]
            previous = prev[:B].clone()
        b = part == "B"
        size = (3 if b else 2) * B
        s = T(state[:size])
        R = T(rot[:size])
        model = Causal(s, net)
        prev = s.new_zeros(size, n + 1)
        if b:
            for x, y in zip(model.state(), fast):
                x[: 2 * B].copy_(y.repeat((2,) + (1,) * (y.ndim - 1)))
            prev.copy_(previous.repeat(3, 1))
        noise = s.new_zeros(size, C, 2, n)
        ref = s.new_zeros(size, H, n)

        def policy():
            return plan(model, s, R, A, ref, noise, prev)

        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):
                policy()
        t.cuda.current_stream().wait_stream(stream)
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            cmd = policy()
        records = []
        hashes = []
        slots = []
        initial = pos.copy()
        goal = target.copy()
        j = np.zeros(B, int)
        L = 600 if b else hold + 500
        for i in range(L):
            if b and i == 200:
                j = np.argmax(np.mean(np.stack([v[0][:B] for v in records]) ** 2, 0), 1)
                for w, k in zip(ws, np.tile(j, 4)):
                    w.injure("flip", k)
            if i % PERIOD == 0:
                theta = np.stack(
                    [
                        searches[0].x,
                        draw(draws[min(i // PERIOD, TRIALS - 1)]),
                        searches[1].x,
                        np.zeros_like(draws[0]),
                    ]
                )
                if b:
                    theta[:] = searches[0].slot
                slots.append(theta.copy())
                theta = theta.reshape(4 * B, 2, 4)
                rewards = []
            refs = np.stack(
                [
                    reference(V, theta, i + h + (20 if b else 0))
                    for h in range(1, H + 1)
                ],
                1,
            )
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
                t.cat([prev[:, 1:], action] + ([] if b else [t.zeros_like(action)]))
                .cpu()
                .numpy()
            )
            if b:

                def digest(k):
                    return hashlib.sha256(
                        b"".join(
                            x[k : k + B].cpu().numpy().tobytes() for x in model.state()
                        )
                    ).hexdigest()

                hashes.append([digest(0), digest(B)])
                if i <= 200:
                    assert hashes[-1][0] == hashes[-1][1]
            depths = np.array([w.tick(a) for w, a in zip(ws, u)])
            state, rot, new = pack(ws)
            z = T(state[:size])
            model.update(s, prev, A, R, z, i + int(b), B if b and i >= 200 else 2 * B)
            if b and i >= 200:
                assert digest(B) == hashes[-1][1]
            s.copy_(z)
            R.copy_(T(rot[:size]))
            alpha = model.alpha[:, 1:].cpu().numpy()
            dist = np.linalg.norm(target - new, axis=1)
            progress = np.linalg.norm(target - pos, axis=1) - dist
            pos = new
            inv = state[:, 0, 4] >= 0
            risk = alarm(state[:, 1:])
            rewards.append(np.stack([progress, inv, risk.mean(1)]))
            records.append((u, pos, state, depths, alpha, progress))
            hit = dist < 0.15
            target[hit] += 2 * np.tile(axis, (4, 1))[hit]
            if not b and i < hold and (i + 1) % PERIOD == 0:
                k = i // PERIOD
                p, v, r = np.mean(rewards, 0)
                for search, offset in zip(searches, [0, 2 * B]):
                    sl = slice(offset, offset + B)
                    search.update(k, draws[k + 1], p[sl] * PERIOD, v[sl], r[sl])
        data = dict(
            zip(
                ["u", "xy", "s", "depth", "alpha", "progress"],
                map(np.stack, zip(*records)),
            )
        )
        assert all(np.isfinite(x).all() for x in data.values())
        file = Path("dev" if dev else "raw") / f"{seed}_{name}_{part}.npz"
        assert not file.exists()
        np.savez(
            file,
            **data,
            initial=initial,
            goal=goal,
            j=j,
            slots=slots,
            hashes=hashes,
            start=[w.start for w in ws],
            seconds=time.monotonic() - start,
            peak=t.cuda.max_memory_reserved(),
        )
        sl = slice(400 if b else hold, None)
        print(
            file,
            round(time.monotonic() - start, 2),
            data["depth"].max(),
            data["progress"][sl].reshape(-1, 4, B).mean((0, 2)) * 50000,
            (data["s"][sl, :, 0, 4] >= 0).reshape(-1, 4, B).mean((0, 2)),
            flush=True,
        )


if __name__ == "__main__":
    dev = sys.argv[1] == "dev"
    if not dev:
        assert sys.argv[1] == "formal"
        for f, h in json.loads(Path("frozen.json").read_text()).items():
            assert sha(f) == h
    for seed in [1, 2] if dev else range(31, 36):
        for name in names:
            run(seed, name)

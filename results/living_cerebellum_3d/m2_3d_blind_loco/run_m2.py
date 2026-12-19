import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from l1 import *
from claiming_3d import claim, vertical
from symcortex_3d import choose, wave
import time, copy
from pathlib import Path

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


def obs(b, idx):
    s, r = b.obs()
    v = np.empty((len(idx), 6))
    for i, row in enumerate(v):
        mj.mj_objectVelocity(b.m, b.d, mj.mjtObj.mjOBJ_BODY, i + 2, row, 0)
    return np.c_[s, v[:, 5], v[:, :3] / 10][idx], r[idx]


def babble(name, seed, k):
    split = 0 if seed < 3 else 302
    b = Body(name, seed, split, 1000 + k)
    rng = np.random.default_rng([seed, split, k, 901, zoo.index(name)])
    n = b.m.nu
    idx, p = rng.permutation(n), rng.permutation(n)
    sign = rng.choice([-1, 1], n)
    data = [obs(b, idx)]
    U = []
    # Hardware shell downstream of the hidden harness. Log back in channel order.
    for a in rng.uniform(-0.12, 0.12, (150, n)):
        s = data[-1][0]
        physical = shell(T(s[:, :13]), T(a[p] * sign)).cpu().numpy()
        u = (physical * sign)[p.argsort()]
        U.append(u)
        b.step((u[p] * sign)[idx.argsort()])
        data.append(obs(b, idx))
    S, R = map(np.stack, zip(*data))
    P, L, C, K = claim(S, R, np.array(U))
    A = b.A[idx][:, idx]
    return b, dict(
        S=S,
        R=R,
        U=U,
        idx=idx,
        p=p,
        sign=sign,
        P=P,
        L=L,
        A=A + A.T,
        K=K,
        C=C,
        F=vertical(S),
        start=b.start,
        before=b.before,
    )


@t.no_grad()
def run(name, seed, net, dev=False):
    start = time.time()
    global B
    B = 4 if dev and dev != "test" else 12
    base, records = zip(*(babble(name, seed, k) for k in range(B)))
    rec = {k: np.array([d[k] for d in records]) for k in records[0]}
    n = base[0].m.nu
    flip = name in ["Snake6", "Quad8"] and dev != True
    # separate uninjured, injured full, frozen, static (each graph)
    labels = (
        ["O"]
        if dev == True
        else ["O", "K", "C", "S", "Z"]
        + (["KI", "CI", "KF", "CF", "KN", "CN"] if flip else [])
    )
    L = len(labels)
    bodies = [copy.deepcopy(b) for _ in labels for b in base]
    A = np.concatenate(
        [rec[dict(O="A", S="K", Z="K").get(l[0], l[0])] * int(l != "Z") for l in labels]
    )
    F = np.tile(rec["F"], (L, 1, 1))
    G = T(A)
    s, R = (
        T(np.tile(rec["S"][:, -1, :, :13], (L, 1, 1))),
        T(np.tile(rec["R"][:, -1], (L, 1, 1, 1))),
    )
    c = Causal(s, net)
    prev = t.zeros_like(s[..., 0])
    idx = np.tile(rec["idx"], (L, 1))
    perm = np.concatenate([rec["p"] if l == "O" else rec["P"] for l in labels])
    pol = np.concatenate([rec["sign"] if l == "O" else rec["L"] for l in labels])
    rows = np.arange(B * L)[:, None]
    wire = perm.argsort(1)[rows, np.tile(rec["p"], (L, 1))]
    gain = pol[rows, wire] * np.tile(rec["sign"], (L, 1))
    gen = t.Generator(device=D).manual_seed(seed * 1000 + zoo.index(name))
    rng = np.random.default_rng([seed, 912, zoo.index(name)])
    order = np.tile(rng.permutation(B) % 2, L)
    history = [[] for _ in order]
    X = [np.array([b.x for b in bodies])]
    trace = []
    motors = []
    root_up = []
    choices = []
    hashes = []
    hit = []
    for i in range(700):
        if i % 50 == 0:
            ids = [choose(h, o) for h, o in zip(history, order)]
            choices.append(ids)
            goal = T(np.stack([wave(a, f, j) for a, f, j in zip(A, F, ids)], 1))
            if dev != True:
                goal[:, 3 * B : 4 * B] = 0
        if flip and i == 350:
            act = np.mean(np.abs(np.array(trace[-100:])[:, B : 2 * B, :, 0]), 0)
            hit = np.array([rng.choice(np.argsort(v)[-n // 2 :]) for v in act])
            gain[np.arange(5 * B, L * B), np.tile(hit, 6)] *= -1
        noise = t.randn(2, 2, B, 32, n, generator=gen, device=D).repeat(1, 1, L, 1, 1)
        inputs = (s, R, prev, goal[i % 50 : i % 50 + 6], noise)
        if i < 3:
            prev, peak = plan(s, G, R, prev, inputs[3], noise, c)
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
        assert t.isfinite(peak).item()
        a = shell(s, prev)
        motor = (a.cpu().numpy()[rows, wire] * gain)[rows, idx.argsort(1)]
        data = [b.step(u) for b, u in zip(bodies, motor)]
        z, Q = [T(np.stack(x)[rows, idx]) for x in zip(*data)]
        motors.append(motor.astype("f"))
        root_up.append([b.d.xmat[1, 8] for b in bodies])
        c.update(s, a, G, R, z, i, (7 if i >= 350 else 9) * B if flip else None)
        assert t.isfinite(sum(v.abs().amax() for v in (*c.state(), a, z, Q))).item()
        trace.append(t.stack([a, red(z), c.alpha, z[..., 0]], -1).cpu().numpy())
        if flip:
            # digest all fast states separately for Full and Frozen
            state = (
                t.cat([v[5 * B : 9 * B].reshape(2, -1) for v in c.state()], 1)
                .cpu()
                .numpy()
            )
            if i < 350:
                state = np.concatenate(
                    [
                        state,
                        *[
                            v[5 * B : 9 * B].reshape(2, -1).cpu().numpy()
                            for v in (z, Q, a, prev, goal[i % 50])
                        ],
                    ],
                    axis=1,
                )
                assert state[0].tobytes() == state[1].tobytes()
            if i == 349:
                anchor = hashlib.sha256(
                    t.cat([v[7 * B : 9 * B].reshape(-1) for v in c.state()])
                    .cpu()
                    .numpy()
                    .tobytes()
                ).hexdigest()
            if i >= 350:
                assert hashlib.sha256(state[1].tobytes()).hexdigest() == anchor
            hashes.append([hashlib.sha256(row.tobytes()).hexdigest() for row in state])
        X.append(np.array([b.x for b in bodies]))
        if i % 50 == 49:
            penalty = (
                np.maximum(0, np.array(trace[-50:])[..., 1].mean((0, 2)) - 0.08) ** 2
            )
            for h, j, y in zip(history, ids, X[-1] - X[-51] - 300 * penalty):
                h.append((j, y))
        s, R = z, Q
    depth = np.array([b.depth for b in bodies])
    print(
        seed,
        name,
        "elapsed",
        round(time.time() - start, 2),
        "depth",
        depth.max(),
        "late",
        ((X[-1] - X[350]) / 7).reshape(L, B).mean(1),
        "peak",
        t.cuda.max_memory_reserved(),
        flush=True,
    )
    np.savez(
        ("test" if dev == "test" else "replicate" if dev else "raw/") + f"{seed}_{name}",
        **rec,
        motors=np.array(motors).reshape(-1, L, B, n),
        root_up=np.array(root_up).reshape(-1, L, B),
        X=np.array(X).reshape(-1, L, B),
        trace=np.array(trace).reshape(-1, L, B, n, 4),
        depth=depth,
        choices=np.array(choices).reshape(-1, L, B),
        hashes=hashes,
        anchor=anchor if flip else "",
        hit=hit,
        labels=labels,
        **counts,
        peak=t.cuda.max_memory_reserved(),
    )


@t.no_grad()
def main():
    dev = sys.argv[1] == "dev"
    if not dev:
        assert sys.argv[1] == "formal" and not list(Path("raw").glob("*"))
        for f, v in json.load(open("frozen.json")).items():
            assert sha(f) == v
    for seed in [1, 2] if dev else range(31, 36):
        net = init(1 if dev else seed)
        for name in names:
            run(name, seed, net, dev)


if __name__ == "__main__":
    main()

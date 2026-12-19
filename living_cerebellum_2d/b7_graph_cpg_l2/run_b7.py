from engine import *
from guard import *
from export import SymNorm, count, fork
from models import load
from graph_cpg import Graph
from cortex_l2 import SymCortex, signs
import numpy as np, time, gc

B = 24
root = Path("../b6_symmetric_norm_prior")
weights = {
    int(p[4:6]): (root / p, h) for h, p in map(str.split, open("weights.sha256"))
}
options = [
    [6, 4 * np.pi, 1.05, 1.15, 8, 0.08, 0.002, 0.32],
    [8, 5 * np.pi, 1.15, 1.55, 8, 0.08, 0.003, 0.25],
]
labels = ["C4", "C6", "Y5", "Tree7", "Spider9", "JointLock-C6", "JointLock-Tree7"]
arms = [
    "GraphCPG-Full",
    "GraphCPG-Synced",
    "DepthWave-SymCortex",
    "FixedStanding",
    "Frozen-GraphCPG",
]
g0 = [1.05, 16, 1.65, 0.1, 0.001, 8, 0.08]


def net_for(seed):
    if seed < 3:
        return load(seed)
    p, h = weights[seed]
    assert sha(p) == h
    model = SymNorm().to(D)
    model.load_state_dict(t.load(p, map_location=D, weights_only=True))
    assert count(model) == 15257 or round(count(model) / 256, 1) == 59.6
    return model.eval().requires_grad_(False)


def flat(state):
    return t.cat([x.flatten() for x in state])


def anti(x):
    return t.cat([x, -x])


@t.no_grad()
def run(seed, label, cfg):
    check_mode()
    start = time.time()
    dev = seed < 3
    inj = label.startswith("Joint")
    assert not dev or label in ["C4", "Fork4"]
    m = 2 if dev else 4 + int(inj)
    n = int(label[-1])
    net = net_for(seed)
    saved = flat(net.parameters())
    world = 5000000 + 1000 * seed + n
    env = Env(world, n, m, fork if label == "Fork4" else tree(n), inj)
    state = env.s.view(m, B, n, 8).clone()
    A = env.A.expand(m, B, n, n).contiguous()
    G = A[0] + A[0].mT
    bank = Causal(net, state, [[0.005, 0.6, 0, 0.01, 0]] * m)
    hp = local_hp(state, [[1, 0.8, 0.35, 4, 0.01]] * m, A)
    prev = t.zeros_like(state[..., 0])
    ledger = []

    def plan(x, goal, last, noise):
        return local(x, A, bank.predict, goal, last, noise, 0.3, 0.006, hp, ledger)

    act = stepper(plan)

    def learn(x, a, y):
        # Causal.update's original freeze skips three rows. Retain one via explicit slice in controllers.
        return (bank.update(x, shell(x, a), A, y, 1, False),)

    update = stepper(learn)
    sg = signs(world, B)
    if dev:
        graphs = {k: Graph(G, opt) for k, opt in enumerate(options)}
    else:
        graphs = {0: Graph(G, cfg), 1: Graph(G, cfg, A[0] - A[0].mT), 3: Graph(G, cfg)}
        if inj:
            graphs[4] = Graph(G, cfg)
        brain = SymCortex(A[2:3], sg, [g0])
    rows = []
    snap = []
    noise = []
    pre = []
    post = []

    def memory(k):
        return flat([x[k] for x in bank.state()] + list(graphs[k].state()))

    for i in range(1000):
        freeze = inj and i >= 500
        if inj and i == 500:
            locked = memory(4).clone()
            bank.freeze_last.fill_(True)
        if i % 50 == 0:
            snap.append(t.stack([flat(g.state()) for g in graphs.values()]))
        goals = {k: g.target() for k, g in graphs.items()}
        if not dev:
            goals[2] = brain.target(i)[:, 0]
        goal = t.stack([goals[k] for k in range(m)], 1)
        prev, cost = act(state, goal, prev, t.randn(2, K, B, n, device=D))
        x = env.x.clone()
        z = env.advance(i, prev.flatten(0, 1)).view(m, B, n, 8)
        dx = (env.x - x).view(m, B)
        cost += (
            update(state, prev, z)[0]
            if i
            else bank.update(state, shell(state, prev), A, z, 0, False)
        )
        red = (reflex(z) >= 0.5).float()
        if not dev:
            brain.observe(i, dx[2:3], red[2:3], t.rand(B, 128, 4, device=D), sg, False)
            cost += brain.peak + flat(brain.state()).abs().amax()
        if i % 50 == 0:
            dist = rr = motion = 0
        dist = dist + dx[:, None, :].transpose(1, 2)
        rr = rr + red
        motion = motion + z[..., 1].abs()
        if i % 50 == 49:
            pair = (
                anti(t.randn(B // 2, n, n, device=D)),
                anti(t.randn(B // 2, n, device=D)),
            )
            noise.append(flat(pair))
            for k, g in graphs.items():
                if k != 3 and not (freeze and k == 4):
                    g.adapt(dist[k], rr[k] / 50, motion[k] / 50, pair)
        if inj:
            if freeze:
                post.append((memory(4).view(t.uint8) != locked.view(t.uint8)).sum())
            else:

                def whole(k):
                    return flat(
                        [memory(k), goal[:, k], prev[k], z[k], dx[k], graphs[k].phase]
                    ).view(t.uint8)

                pre.append((whole(0) != whole(4)).sum())
        cost += (
            flat(bank.state()).abs().amax()
            + goal.abs().amax()
            + z.abs().amax()
            + env.E[-1].abs().amax()
        )
        rows.append(
            (
                dx,
                red,
                t.stack([g.phase for g in graphs.values()]),
                cost,
                z[..., 1],
                prev,
            )
        )
        state = z
    check_mode()
    assert (
        ledger == [(32, 6)] * 4
        and t.equal(saved, flat(net.parameters()))
        and not saved.requires_grad
    )
    out = {
        k: t.stack(v).cpu().numpy()
        for k, v in zip(["dx", "red", "phase", "peak", "speed", "cmd"], zip(*rows))
    }
    for k, v in dict(
        snap=t.stack(snap),
        noise=t.stack(noise),
        hit=env.hit,
        A=A[0],
        end=t.stack([flat(g.state()) for g in graphs.values()]),
    ).items():
        out[k] = v.cpu().numpy()
    if inj:
        for k, v in [("pre", pre), ("post", post)]:
            out[k] = t.stack(v).cpu().numpy()
            assert not out[k].any(), k
    assert all(np.isfinite(x).all() for x in out.values())
    path = Path("dev" if dev else "raw") / f"{seed}_{label}.npz"
    np.savez(
        path,
        **out,
        audit=[*calls.values(), t.cuda.max_memory_reserved()],
        lock="dev" if dev else sha("frozen.json"),
    )
    print(path, round(time.time() - start, 2), t.cuda.max_memory_reserved(), flush=True)


if __name__ == "__main__":
    with t.cuda.stream(t.cuda.Stream()):
        dev = sys.argv[1] == "dev"
        if dev:
            cfg = None
        else:
            f = json.load(open("frozen.json"))
            assert all(sha(k) == v for k, v in f["sha"].items())
            cfg = f["cfg"]
        for seed in [1, 2] if dev else range(31, 36):
            for label in ["C4", "Fork4"] if dev else labels:
                if not dev and Path(f"raw/{seed}_{label}.npz").exists():
                    continue
                gc.collect()
                t.cuda.empty_cache()
                run(seed, label, cfg)

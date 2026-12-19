from soup_step import B1
from run_b5 import *
from soup_step import sim, check
from dev import grid
import ast, inspect, claimer
from scipy.sparse.csgraph import shortest_path
from scipy.stats import t as student
from glob import glob


def equal(x, y):
    assert np.array_equal(x, y)


@t.no_grad()
def interference(seed, f):
    net = load(seed)
    graph = t.tensor(f["graphs"][:2], device=D)
    state = t.tensor(f["trace"][-1], device=D).repeat(2, 1, 1, 1)
    sg = np.sign(f["plans"][0, 0, :, 2])
    t.manual_seed(seed)
    noise = t.randn(2, K, B, state.shape[-2], device=D)

    def trial():
        bank = Causal(net, state, [params] * 2)
        brain = SymCortex(graph, sg, [grid[0]] * 2)
        goal = brain.target(0)
        act, cost = local(
            state,
            graph,
            bank.predict,
            goal,
            t.zeros_like(state[..., 0]),
            noise,
            0.3,
            0.006,
            local_hp(state, [config] * 2, graph),
            [],
        )
        bank.update(state, shell(state, act), graph, state, 0, False)
        brain.observe(49, state[..., 0].mean(-1), state[..., 0], None, sg, False)
        brain.observe(
            99,
            state[..., 0].mean(-1),
            state[..., 0],
            state.new_full((B, 128, 4), 0.3),
            sg,
            False,
        )
        return [
            v[1].cpu().numpy().tobytes()
            for v in (goal[0], act, *bank.state(), *brain.state())
        ]

    clean = trial()
    graph[0].zero_()
    state[0].fill_(-0.5)
    assert clean == trial()


def audit():
    check_mode()
    assert (
        sha("soup_step.py")
        == sha("../b4_body_claiming/soup_step.py")
        == sha("../b3c_decentralized_l1/soup_step.py")
    )
    for fn in (
        claimer.pure,
        claimer.dynamics,
        claimer.endpoint,
        claimer.orient,
        SymCortex,
        Causal,
        local,
    ):
        tree = ast.parse(inspect.getsource(fn))
        forbidden = {
            "geometry",
            "tree",
            "matrices",
            "body",
            "env",
            "obs",
            "motor",
            "parent",
            "truth",
            "graph",
            "SoupEnv",
            "eval",
            "exec",
            "getattr",
        }
        assert not forbidden.intersection(
            {getattr(v, "id", getattr(v, "attr", None)) for v in ast.walk(tree)}
        )
    weights = {str(s): sha(check(B1 / f"raw/{s}_NoZ.pt")) for s in range(31, 36)}
    err = []
    for seed in (1, 2):
        for n in (3, 4):
            e = SoupEnv(seed, n, 8, 240)
            S, U, *_ = sim(seed, n, 8, 240)
            seq = t.stack([e.s] + [e.step(a) for a in e.U.transpose(0, 1)])
            err.append(float((seq - S).abs().max()))
            assert t.equal(t.stack(e.actions), U)
    assert max(err) == 0
    u = t.rand(B, 128, 4, device=D)
    p = SymCortex.candidates(u)
    assert t.equal(p[:, :128] * p.new_tensor([1, 1, -1, 1]), p[:, 128:])
    x = SymCortex.phi(p)
    assert t.allclose(x[:, :128] * p.new_tensor([1, -1, 1, -1, 1, 1]), x[:, 128:])
    files = sorted(glob("dev/*.npz") + glob("d[1-6]/*.npz"))
    assert len(files) == 13
    peak = 0
    for path in files:
        f = dict(np.load(path))
        assert all(np.isfinite(v).all() for v in f.values())
        equal(f["counts"], [0, 0, 750, 1200])
        peak = max(peak, int(f["peak"]))
        seed, n = map(int, Path(path).stem.split("_"))
        assert seed in [1, 2] and n in [3, 4]
        plan = f["plans"]
        sg = signs(5100000 + seed * 1000 + n, B)
        assert (sg > 0).sum() == 12
        equal(np.sign(plan[0, ..., 2]), np.broadcast_to(sg, plan[0, ..., 2].shape))
        equal(plan[1], plan[0] * [1, 1, -1, 1])
        assert (plan >= [0.4, 8, -np.pi - 1e-6, -0.200001]).all() and (
            plan <= [1.25, 18, np.pi + 1e-6, 0.200001]
        ).all()
        p, s, a, e = [
            v.numpy()
            for v in pure(t.tensor(f["codes"]), t.tensor(f["trace"][..., [1, 4, 5, 7]]))
        ]
        for j in range(1, len(plan[0]), 2):
            for key, val in zip(["pair", "sign", "graphs"], [p, s, e]):
                equal(f[key][j], val)
        equal(e + e.transpose(0, 2, 1), a + a.transpose(0, 2, 1))
        for g in e:
            dist = shortest_path(g, directed=False)
            root = g.sum(1).argmin()
            assert dist[root].max() == dist.max() and g[:, root].sum() == 1
        if path.startswith("dev/"):
            interference(seed, f)
            equal(plan[0, ::2, 0, :2], np.array(grid, "f")[:, :2])
            equal(abs(plan[0, ::2, 0, 2]), np.array(grid, "f")[:, 2])
    assert peak < 3e9
    check_mode()
    return dict(
        stage="Dev",
        batches=len(files),
        peak_reserved_bytes=peak,
        open_loop_max=max(err),
        weights=weights,
        nonfinite=0,
        **calls,
        interference_batches=4,
        formal_batches=0,
    )


if __name__ == "__main__":
    Path("results/audit.json").write_text(json.dumps(audit(), indent=2))

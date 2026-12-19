from soup_step import B1
from run_b5 import *
from soup_step import sim, check
from seal import spec

grid = [spec()["chosen"]]
import ast, inspect, claimer
from scipy.sparse.csgraph import shortest_path
from scipy.stats import t as student
from glob import glob


def equal(x, y):
    assert np.array_equal(x, y)


@t.no_grad()
def interference(seed, f):
    net = load(seed)
    graph = t.tensor(f["graphs"][[0, 2]], device=D)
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


@t.no_grad()
def audit():
    assert (
        validate() == spec()
        and sha("frozen.json")
        == "aaeca7e9ebae8fbe542cc9f60fdb6312dd80a321d87653a4f995f13315b626a5"
    )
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
    files = sorted(glob("raw/*.npz"))
    assert len(files) == 45
    peak = 0
    for seed, part, n, world in cases():
        f = dict(np.load(f"raw/{seed}_{part}_{n}.npz"))
        assert all(np.isfinite(v).all() for v in f.values())
        equal(f["counts"], [0, 0, 750, 1200])
        peak = max(peak, int(f["peak"]))
        m = len(arms[part])
        d = 5 if part == "A" else 6
        assert f["data"].shape == (600, m, B, 2)
        plan = f["plans"]
        assert plan.shape == (12, m, B, 4)
        sg = signs(world, B)
        assert (sg > 0).sum() == 12
        init = np.array([1.05, 16, 1.65, 0], "f") * np.stack(
            [np.ones(B), np.ones(B), sg, np.ones(B)], 1
        )
        equal(plan[0, :d], np.broadcast_to(init, (d, B, 4)))
        equal(plan[1, :d], plan[0, :d] * [1, 1, -1, 1])
        assert (abs(plan[:, :d, ..., 2]) <= np.pi + 1e-6).all()
        if part == "A":
            equal(
                plan[:, -1],
                np.broadcast_to(np.array([0.75, 13, 0, 0], "f"), (12, B, 4)),
            )
        else:
            assert f["checks"].shape == (600,) and f["checks"].all()
            equal(f["before"], f["after"])
            equal(f["data"][:300, :3], f["data"][:300, 3:])
            equal(plan[:7, :3], plan[:7, 3:])
            equal(plan[6:, 3:], np.broadcast_to(plan[6, 3:], plan[6:, 3:].shape))
        body = BlindBodyWrapper(
            world, n, m, False, "PolarityFlip" if part == "B" else "", 600
        )
        u = excite(n, B, 0.36, 125)
        equal(u.cpu().numpy(), f["codes"])
        equal(body.start(u).cpu().numpy(), f["trace"])
        p, s, a, e = pure(u, t.tensor(f["trace"][..., [1, 4, 5, 7]], device=D))
        truth = (body.p, body.sign, body.graph)
        routes = [truth, (p, s, t.tensor(geometry(f["trace"]), device=D)), (p, s, e)]
        routes += (
            [(p, s, a), (p, s, t.zeros_like(a)), truth, truth]
            if part == "A"
            else routes.copy()
        )
        for j, r in enumerate(routes):
            for key, val in zip(["pair", "sign", "graphs"], r):
                equal(f[key][j], val.cpu().numpy())
            equal(f["accuracy"][j], scores(*r, body).cpu().numpy())
        a, e = a.cpu().numpy(), e.cpu().numpy()
        equal(e + e.transpose(0, 2, 1), a + a.transpose(0, 2, 1))
        for g in e:
            dist = shortest_path(g, directed=False)
            root = g.sum(1).argmin()
            assert (
                root == np.flatnonzero(dist.max(1) == dist.max())[0]
                and g[:, root].sum() == 1
            )
        interference(seed, f)
    assert peak < 3e9
    check_mode()
    return dict(
        stage="formal",
        formal_batches=45,
        part_A=35,
        part_B=10,
        peak_reserved_bytes=peak,
        open_loop_max=max(err),
        weights=weights,
        nonfinite=0,
        **calls,
        interference_batches=45,
        balanced_probe_batches=45,
        frozen_tick_checks=6000,
        static_ast=True,
        tf32=False,
        deterministic=True,
        torch=t.__version__,
        device=t.cuda.get_device_name(),
        g0_sha256=spec()["g0_sha256"],
    )


if __name__ == "__main__":
    Path("results/audit.json").write_text(json.dumps(audit(), indent=2))

from isolation import interference
from run_b4 import *
import ast, inspect
from claimer import dynamics


def static():
    for path in ["claimer.py", "controllers.py", "cortex_l2.py", "models.py"]:
        treecode = ast.parse(Path(path).read_text())
        banned = set(
            "tree matrices SoupEnv sim stream BlindBodyWrapper gi_frame f_locals motor obs sign_truth graph_truth hit world env body inspect eval exec globals locals getattr_hidden backward autograd".split()
        )
        for node in ast.walk(treecode):
            if isinstance(node, ast.ImportFrom):
                assert all(a.name != "*" and a.name not in banned for a in node.names)
            if isinstance(node, ast.Name):
                assert node.id not in banned, node.id
            if isinstance(node, ast.Attribute):
                assert node.attr not in banned or node.attr == "eval", node.attr
    assert list(inspect.signature(claim).parameters) == ["u", "trace", "hp"]
    assert (
        list(inspect.signature(local).parameters)
        == "s A predict goal prev knots lr lu hp ledger".split()
    )
    assert "x[..., [1, 4, 5, 7]]" in inspect.getsource(claim)
    assert not any(
        w in inspect.getsource(dynamics)
        for w in ["angle", "arctan", "cos(", "sin(", "geometry"]
    )
    source = Path("run_b4.py").read_text()
    for fragment in [
        "claim(u, trace, hp[2:])",
        "graph = graphs[:m]",
        "Ca: (p, s, a)",
        "Ki: (p, s, k)",
        "Cortex(graph, B",
        "shell(state[:m], act)",
    ]:
        assert fragment in source, fragment


@t.no_grad()
def inspect_case(seed, task, n, world, hp):
    with np.load(f"raw/{seed}_{task}_{n}.npz") as f:
        assert all(np.isfinite(f[key]).all() for key in f)
        data = f["data"]
        T = len(data)
        assert T == (600 if task in ("Crawl", "PolarityFlip") else 240)
        assert data.shape == (T, len(arms(task)), 24, 4)
        assert f["counts"].tolist() == [0, 0, T + 150, 2 * T]
        assert int(f["peak"]) < 3e9
        rng = np.random.default_rng(world + 500000)
        perm = lambda: np.stack([rng.permutation(n) for _ in range(24)])
        q, m = perm(), perm()
        pair = np.take_along_axis(m.argsort(1), q, 1)
        sign = np.ones_like(q)
        if task == "Shuffled+Sign":
            sign -= 2 * (perm() < (n // 2 + n % 2 * (np.arange(24) % 2))[:, None])
        truth = matrices(tree(n))[0].cpu().numpy()[q[:, :, None], q[:, None, :]]
        eq = np.testing.assert_array_equal
        P, S, G = f["pair"], f["sign"], f["graphs"]
        for x, y in zip(
            [P[0], S[0], G[0], P[3], S[3], G[3], P[4]],
            [pair, sign, truth, pair, sign, 0, perm()],
        ):
            eq(x, y)
        codes = f["codes"]
        assert (
            abs(codes.mean(0)).max() < 1e-5
            and abs(codes[:, 0].T @ codes[:, 0] / 9.72 - np.eye(n)).max() < 1e-4
        )
        eq(codes, excite(n, 24, *hp[:2]).cpu().numpy())
        values = claim(
            t.tensor(codes, device=D), t.tensor(f["trace"], device=D), hp[2:]
        )
        for x, y in zip([P[1], S[1], G[1], G[2]], values):
            eq(x, y.cpu().numpy())
        eq(P[2], P[1])
        eq(S[2], S[1])
        if task == "Shuffled+Sign":
            eq(P[5], pair)
            eq(S[5], 1)
            eq(G[5], truth)
        for j, idx in enumerate([1, 2, 4]):
            g = G[idx]
            eq(g.sum((1, 2)), n - 1)
            assert g.sum(2).max() == 1
            und = np.minimum(
                g + g.transpose(0, 2, 1), truth + truth.transpose(0, 2, 1)
            ).sum((1, 2)) / (2 * n - 2)
            dr = np.minimum(g, truth).sum((1, 2)) / (n - 1)
            root = ((g.sum(2) == 0) & (truth.sum(2) == 0)).any(1)
            np.testing.assert_allclose(
                f["accuracy"][j],
                np.stack(
                    [(P[idx] == pair).mean(1), (S[idx] == sign).mean(1), und, dr, root],
                    1,
                ),
                atol=1e-6,
            )
        paths = np.linalg.matrix_power(G, n)
        eq(paths, 0)
        if T == 600:
            depth = np.linalg.inv(np.eye(n) - G).sum(-1) - 1
            eq(f["depth"], depth)
        if task == "PolarityFlip":
            assert f["before"].tobytes() == f["after"].tobytes()
            for v in [P, S, G]:
                eq(v[-2:], v[1:3])
            assert data[:300, 1:3].tobytes() == data[:300, -2:].tobytes()
        interference(f, task, seed, hp[2:])
        return int(f["peak"])


@t.no_grad()
def audit():
    cfg = validate()
    static()
    check_mode()
    assert cfg["cases"] == [list(x) for x in cases()]
    assert sha("soup_step.py") == sha("../b3c_decentralized_l1/soup_step.py")
    errors = equivalence()
    assert max(errors.values()) == 0.0
    weights = {}
    for i in range(31, 36):
        net = load(i)
        assert all(not p.requires_grad for p in net.parameters())
        weights[str(i)] = sha(check(B1 / f"raw/{i}_NoZ.pt"))
    peaks = [inspect_case(*case, cfg["hp"]) for case in cases()]
    check_mode()
    return dict(
        open_loop_max_error=max(errors.values()),
        errors=errors,
        weights=weights,
        parameters=sum(p.numel() for p in net.parameters()),
        cases=len(peaks),
        bodies=24 * len(peaks),
        max_reserved_bytes=max(peaks),
        calls=calls,
        nonfinite=0,
        static_blind=True,
        interference_tests=len(peaks),
        replayed_claims=len(peaks) * 24,
        frozen_l1_byte_pairs=2 * 24 * 10,
        tf32=False,
        deterministic=True,
    )


if __name__ == "__main__":
    Path("results/audit.json").write_text(json.dumps(audit(), indent=2))

import ast, inspect, re
from run_m7 import *


def controls():
    for path in [
        Path("l1_cerebellum.py"),
        Path("l2_synergy.py"),
        base / "model_root_3d.py",
        Path("run_m7.py"),
    ]:
        source = path.read_text()
        tree = ast.parse(source)
        driver = path.name == "run_m7.py"
        if not driver:
            assert not re.search(
                r"snake|quad|hex|alien|hip|knee|x_body|y_body|body_x|body_y|mujoco|mjmodel|mjdata|subtree_com|qpos|world|target_xy|species|morph|machine",
                source,
                re.I,
            )
        for node in ast.walk(tree):
            if not driver and isinstance(node, (ast.Import, ast.ImportFrom)):
                libs = (
                    [node.module]
                    if isinstance(node, ast.ImportFrom)
                    else [x.name for x in node.names]
                )
                assert set(libs) <= (
                    {"numpy"}
                    if path.name == "l2_synergy.py"
                    else {"model_root_3d", "os", "torch", "torch.nn.functional"}
                )
            if isinstance(node, ast.Call):
                f = ast.unparse(node.func)
                assert f.split(".")[-1] not in [
                    "backward",
                    "grad",
                    "exec",
                    "eval" if not driver else "exec",
                    "getattr",
                    "__import__",
                    "set_grad_enabled" if not driver else "enable_grad",
                    "train",
                    "enable_grad",
                ]
            if not driver and isinstance(node, (ast.If, ast.IfExp)):
                assert ast.unparse(node.test) in [
                    "sym",
                    "self.sym",
                    "i",
                    "i == 0",
                    "len(A) <= 4",
                    "k >= 8 and k % 5",
                    "k < 20",
                    "k + 1 < TRIALS",
                ], ast.unparse(node.test)
    for f, args in [
        (plan, "model s R A ref noise prev"),
        (modes, "A"),
        (Search, "A noise"),
        (Search.update, "self k noise progress inverted risk"),
        (reference, "V x step"),
        (pd, "s ref"),
    ]:
        assert list(inspect.signature(f).parameters) == args.split()
    assert (
        t.Tensor.backward is t.autograd.backward is t.autograd.grad is guard
        and not t.is_grad_enabled()
    )
    for seed in range(31, 36):
        net = prior(seed)
        assert all(not p.requires_grad and p.grad is None for p in net.parameters())
    rng = np.random.default_rng(51)
    z = rng.standard_normal((1, 2, 4), dtype="f")
    signs = np.array(
        [[1 if k >> i & 1 else -1 for i in range(8)] for k in range(256)], "f"
    ).reshape(-1, 2, 4)
    assert np.array_equal(draw(z * signs), draw(z) * signs)
    for name in names:
        w = Body(name, 1, 0, 3)
        n = w.m.nu
        G = adjacency(w.A)
        V = modes(G)
        assert np.allclose(V.T @ V, np.eye(4), atol=1e-6)
        assert np.array_equal(Search(G, z * signs).x, draw(z) * signs)
        for k in range(40):
            assert np.allclose(
                reference(V, reverse(z), k), reference(V, z, -k), atol=1e-6
            )
        for i in range(45):
            w.tick(rng.uniform(-0.2, 0.2, n))
        state, rot = w.obs()
        pos = w.d.subtree_com[1, :2]
        goal = pos + [1.8, 0.5]
        end = pos + [0.02, -0.01]
        noise = T(rng.standard_normal((1, C, 2, n), dtype="f"))
        cmds = []
        for a, shift in [(0, 0), (0.73, [13.0, -8.0]), (-2.1, [-5.0, 11.0])]:
            c, s = np.cos(a), np.sin(a)
            U = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            p, g, e = np.array([pos, goal, end]) @ U[:2, :2].T + shift
            progress = np.linalg.norm(p - g) - np.linalg.norm(e - g)
            search = Search(G, z)
            search.update(8, z, np.array([progress]), np.zeros(1), np.zeros(1))
            ref = T(np.stack([reference(V, search.x, h) for h in range(1, H + 1)], 1))
            state_t = T(state[None])
            cmd = plan(
                Causal(state_t, net),
                state_t,
                T(local((U @ rot)[None])),
                T(w.A),
                ref,
                noise,
                T(np.zeros((1, n + 1))),
            )
            cmds.append(cmd.cpu().numpy())
        assert all(x.tobytes() == cmds[0].tobytes() for x in cmds)
    return dict(se2_max_diff=0.0, sign_patterns=len(signs), backward=0, grad=0)

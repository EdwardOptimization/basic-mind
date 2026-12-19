from run_b7 import *
import ast


def same(x, y):
    assert x.shape == y.shape and x.tobytes() == y.tobytes()


@t.no_grad()
def audit():
    check_mode()
    f = json.load(open("frozen.json"))
    assert all(sha(p) == h for p, h in f["sha"].items())
    archive = {p: h for h, p in map(str.split, open(root / "checksums.sha256"))}
    for p in ("soup_step.py", "soup_env.py", "models.py", "prior.py", "export.py"):
        assert sha(p) == sha(root / p) == archive[p]
    assert sha("cortex_l2.py") == sha("../b5_formal_zero_prior_blind/cortex_l2.py")
    source = Path("graph_cpg.py").read_text()
    assert not any(
        x in source.lower()
        for x in [
            "depth",
            "root",
            "parent",
            "tree",
            "spider",
            "arange",
            "jointlock",
            "hit",
        ]
    )
    assert "0: Graph(G, cfg)" in Path("run_b7.py").read_text()
    for p in Path(".").glob("*.py"):
        assert not any(
            isinstance(c, ast.Call)
            and isinstance(c.func, ast.Attribute)
            and c.func.attr in ("grad", "backward")
            for c in ast.walk(ast.parse(p.read_text()))
        )
    dev = []
    for file in sorted(Path("dev").glob("*.npz")):
        with np.load(file) as data:
            assert data["lock"] == "dev" and not data["audit"][:2].any()
            velocity = data["dx"][700:].mean((0, 2)) * 50
            red = data["red"][700:].mean((0, 2, 3))
            dev.append((velocity - 8 * np.maximum(0, red - 0.08) ** 2).tolist())
    assert dev == f["dev"] and f["cfg"] == options[np.argmax(np.mean(dev, 0))]
    # Reflection of all probes from a common environment must reflect the entire edge search.
    t.manual_seed(12)
    A = matrices(tree(7))[0].expand(B, 7, 7).contiguous()
    left, right = Graph(A + A.mT, f["cfg"]), Graph(A.mT + A, f["cfg"])
    for i in range(20):
        e = t.randn(B, 7, 7, device=D)
        h = t.randn(B, 7, device=D)
        signals = t.randn(B, 1, device=D), t.rand_like(h), t.rand_like(h)
        left.adapt(*signals, (e, h))
        right.adapt(*signals, (-e, h))
        assert t.equal(left.psi, -right.psi) and t.equal(left.a, right.a)
    hashes = {}
    for seed, (p, h) in weights.items():
        assert archive["raw/" + p.name] == sha(p) == h
        net = net_for(seed)
        hashes[seed] = h
        assert not any(x.requires_grad for x in net.parameters())
        for n in range(4, 10):
            if n == 8:
                continue
            A = matrices(tree(n))[0].expand(B, n, n).contiguous()
            s = t.randn(B, n, 8, device=D)
            u = t.randn(B, n, device=D)
            assert all(
                t.equal(x, y) for x, y in zip(*[net(s, u, s, g) for g in (A, A.mT)])
            )
    largest = 0
    locked = 0
    residual = 0
    windows = 0
    for seed in range(31, 36):
        for label in labels:
            n = int(label[-1])
            inj = label.startswith("Joint")
            d = np.load(f"raw/{seed}_{label}.npz")
            assert d["lock"] == sha("frozen.json")
            for key in d.files:
                if key != "lock":
                    assert np.isfinite(d[key]).all()
            g, b, peak = d["audit"]
            assert g == b == 0 and peak < 3e9
            largest = max(largest, int(peak))
            snap = np.concatenate([d["snap"], d["end"][None]])
            noise = d["noise"].reshape(20, -1)
            cut = B * n * n
            E = noise[:, :cut].reshape(20, B, n, n)
            H = noise[:, cut:].reshape(20, B, n)
            A = d["A"]
            G = A + A.transpose(0, 2, 1)
            for z in [H, E, (E - E.swapaxes(-1, -2)) * G]:
                assert np.array_equal(z[:, :12], -z[:, 12:])
            windows += len(noise)
            a = snap[:, :, : B * n].reshape(21, -1, B, n)
            p = snap[:, :, B * n : B * n + cut].reshape(21, -1, B, n, n)
            assert not p[0].any() and (a[0] == np.float32(f["cfg"][2])).all()
            assert (
                (a >= 0.05).all()
                and (a <= 1.35).all()
                and abs(p).max() <= np.float32(np.pi)
            )
            assert not (p + p.swapaxes(-1, -2)).any() and not (p * (1 - G)).any()
            assert not p[:, 2].any() and (a[:, 2] == a[0, 2]).all()
            assert (a[:, 1] == a[:, 1, :, :1]).all()
            assert np.array_equal(
                p[:, 1], p[:, 1, :, 1:2, :1] * (A - A.transpose(0, 2, 1))
            )
            # Verify each sampled oscillator transition with a separate array implementation.
            ph = d["phase"]
            for k in range(20):
                prev = (
                    np.concatenate([np.zeros_like(ph[:1]), ph[:-1]]) if k == 0 else ph
                )
                x = prev[:50] if k == 0 else ph[k * 50 - 1 : k * 50 + 49]
                delta = x[..., None, :] - x[..., :, None] - p[k]
                expected = x + 0.02 * (
                    f["cfg"][1] + f["cfg"][0] * (G * np.sin(delta)).sum(-1)
                )
                residual = max(
                    residual, float(np.max(abs(expected - ph[k * 50 : k * 50 + 50])))
                )
            assert residual < 5e-5
            if inj:
                assert (
                    d["pre"].shape == d["post"].shape == (500,)
                    and not d["pre"].any()
                    and not d["post"].any()
                )
                for key in ["phase", "cmd", "speed", "red", "dx"]:
                    x = d[key]
                    same(x[:500, 0], x[:500, -1])
                same(snap[:11, 0], snap[:11, -1])
                for x in snap[10:, -1]:
                    same(x, snap[10, -1])
                clean = np.load(f"raw/{seed}_{label.split('-')[1]}.npz")
                same(clean["hit"], d["hit"])
                assert (d["hit"].sum(-1) == 1).all()
                locked = max(locked, float(abs(d["speed"][500:] * d["hit"]).max()))
            d.close()
    assert locked < 0.001
    amendment = json.load(open("amendment.json"))
    assert all(sha(p) == h for p, h in amendment.items())
    assert (
        Path("retained.py")
        .read_text()
        .replace('        self.mask_storage = self.it.gi_frame.f_locals["mask"]\n', "")
        == Path("engine.py").read_text()
    )
    exact = {
        (int(i), l): h
        for i, l, h, result in map(str.split, open("confirm.log"))
        if result == "exact"
    }
    assert exact == {
        (i, l): sha(f"raw/{i}_{l}.npz") for i in range(31, 36) for l in labels[-2:]
    }
    errors = dict((s, float(v)) for s, v in map(str.split, open("physics.log")))
    assert set(errors) == set(labels) and not any(errors.values())
    check_mode()
    return dict(
        B1_open_loop=errors,
        amendment=sha("amendment.json"),
        injury_replays=len(exact),
        weights=hashes,
        parameters=count(net),
        max_reserved_bytes=largest,
        backward=0,
        grad=0,
        nonfinite=0,
        orientation_error=0,
        reflected_search_error=0,
        depth_free_full=True,
        paired_noise_windows=windows,
        phase_step_max_error=residual,
        locked_max_normalized_speed=locked,
        pre_mismatch_bytes=0,
        post_mismatch_bytes=0,
        lock=sha("frozen.json"),
    )


if __name__ == "__main__":
    Path("results/audit.json").write_text(json.dumps(audit(), indent=2))

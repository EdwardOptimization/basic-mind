from run_b3 import *

LOCK = "60d382adbdfe75cdf3d84c0ee279b4e8a43ff817de8ce34d51a82a819abac60a"


def same(a, b):
    assert np.array_equal(a.view(np.uint8), b.view(np.uint8))


@t.no_grad()
def audit():
    assert sha("frozen.json") == LOCK
    cfg = validate()
    check_mode()
    for p in ["soup_step.py", "models.py", "controllers.py"]:
        assert sha(p) == sha(Path("../b2b_causal_self_healing") / p)
    assert (
        Path(sys.modules["soup_env"].__file__).resolve()
        == (B1 / "soup_env.py").resolve()
    )
    errors = equivalence()
    assert max(errors.values()) == 0
    weights = {}
    for seed in range(31, 36):
        net = load(seed)
        assert all(
            not p.requires_grad and p.dtype == t.float32 for p in net.parameters()
        )
        assert round(sum(p.numel() for p in net.parameters()) / 256, 2) == 48.1
        weights[seed] = sha(B1 / f"raw/{seed}_NoZ.pt")
    assert len(set(weights.values())) == 5
    assert len(list(Path("raw").glob("*.npz"))) == 55
    memory = trauma = 0
    stream = []
    for seed, suite, n, world in cases():
        file = Path(f"raw/{seed}_{suite}_{n}.npz")
        with np.load(file) as z:
            hurt = suite in ("PolarityFlip", "JointLock")
            d = z["data"]
            assert d.shape == (600, 6 + hurt, B, 8) and d.dtype == np.float32
            assert z["world"] == world and not z["calls"].any()
            assert z["checks"].shape == (600,)
            assert np.isfinite(d).all() and np.isfinite(z["checks"]).all()
            assert (z["hit"].sum(1) == 1).all()
            assert ((d[..., 1:3] >= 0) & (d[..., 1:3] <= 1)).all()
            assert (d[:, :3, :, 4] == 1).all() and not d[:, :3, :, 5].any()
            assert not d[..., 6][:, [0, 2]].sum(2)[np.arange(600) % 50 != 49].any()
            assert d[..., 6][:, [0, 2]].sum() == 2 * 12 * B
            memory = max(memory, int(z["peak"]))
            if hurt:
                trauma += 1
                a = z["states"]
                b = z["trace"]
                assert a.shape == (600, 2, B, 170 * n + 13) and b.shape == (
                    300,
                    2,
                    B,
                    11 * n + 1,
                )
                assert np.isfinite(a).all() and np.isfinite(b).all()
                same(b[:, 0], b[:, 1])
                same(a[:300, 0], a[:300, 1])
                same(d[:300, 3], d[:300, 4])
                same(a[300:, 1], np.broadcast_to(a[299, 1], a[300:, 1].shape))
                assert not d[300:, 4, :, 5:7].any()
                assert (a[300:, 0] != a[299, 0]).any()
                hit = z["hit"][None, None]
                assert np.array_equal((a[..., :n] * hit).sum(-1), d[:, 3:5, :, 3])
                start = 166 * n + 8
                assert np.array_equal(
                    (a[:-1, :, :, start : start + n] * hit).sum(-1), d[1:, 3:5, :, 4]
                )
                assert (d[0, 3:5, :, 4] == 1).all()
                obs = b[..., 2 * n : 10 * n].reshape(300, 2, B, n, 8)
                np.testing.assert_allclose(
                    (
                        np.maximum.reduce(
                            [
                                abs(obs[..., 7]) / 0.72,
                                abs(obs[..., 0]) / 1.5,
                                obs[..., 6] / 1.1,
                            ]
                        )
                        >= 1
                    ).mean(-1),
                    d[:300, 3:5, :, 1],
                    atol=1e-6,
                )
                assert np.array_equal(b[..., -1], d[:300, 3:5, :, 0])
        stream.append(str(file))
    assert memory < 3e9 and trauma == 20
    check_mode()
    return dict(
        lock=LOCK,
        physics={p: sha(p) for p in ["soup_step.py", str(B1 / "soup_env.py")]},
        errors=errors,
        open_loop_max=max(errors.values()),
        weights=weights,
        autograd=calls,
        nonfinite=0,
        peak_reserved=memory,
        tf32=False,
        deterministic=True,
        dtype="float32",
        batches=len(stream),
        trauma_batches=trauma,
        frozen_byte_mismatches=0,
        updated_frozen_ticks=0,
        arms=names,
    )


if __name__ == "__main__":
    Path("results/audit.json").write_text(json.dumps(audit(), indent=2))

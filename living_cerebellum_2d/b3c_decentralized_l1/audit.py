from run_b3c import (
    validate,
    cases,
    names,
    equivalence,
    check_mode,
    sha,
    load,
    t,
    Path,
    json,
    np,
)


def audit():
    cfg = validate()
    weights = {}
    for seed in range(31, 36):
        net = load(seed)
        assert all(
            not p.requires_grad and p.dtype == t.float32 and t.isfinite(p).all()
            for p in net.parameters()
        )
        weights[str(seed)] = sha(f"../b1_morph_soup_model/raw/{seed}_NoZ.pt")
    eq = equivalence()
    assert max(eq.values()) == 0.0
    check_mode()
    peak = count = trauma = 0
    diffs = {}
    standing_diff = np.zeros(10)
    old = Path("../b3b_isomorphic_l2")
    assert sha("soup_step.py") == sha(old / "soup_step.py")
    for seed, suite, n, world in cases():
        fault = suite in ["PolarityFlip", "JointLock"]
        path = Path(f"raw/{seed}_{suite}_{n}.npz")
        arms = names(fault)
        with np.load(path) as z, np.load(old / path) as b:
            assert list(z["arms"]) == arms and int(z["world"]) == world == int(
                b["world"]
            )
            assert np.array_equal(z["hit"], b["hit"])
            d = z["data"]
            assert d.shape == (600, len(arms), 24, 10) and d.dtype == np.float32
            assert (
                np.isfinite(d).all()
                and np.isfinite(z["checks"]).all()
                and not z["calls"].any()
            )
            assert np.array_equal(
                z["ledger"], np.tile([[64, 6], [32, 6], [32, 6]], (600, 1))
            )
            peak = max(peak, int(z["peak"]))
            assert peak < 3e9
            other = b["data"]
            for j, k in [(1, 3), (-2, -2), (-1, -1)]:
                delta = abs(d[:, j, :, :6] - other[:, k, :, :6])
                diffs[arms[j]] = max(diffs.get(arms[j], 0.0), float(delta.max()))
            if fault:
                trauma += 1
                st, tr = z["states"], z["trace"]
                assert np.isfinite(st).all() and np.isfinite(tr).all()
                assert st.shape[:3] == (600, 2, 24) and tr.shape[:3] == (300, 2, 24)
                for x in [st[:300], tr, d[:300, 2:4]]:
                    assert x[:, 0].tobytes() == x[:, 1].tobytes()
                assert st[300:, 1].tobytes() == st[299, 1].tobytes() * 300
                assert not np.array_equal(st[599, 0], st[299, 0])
            else:
                assert np.all(d[:50, 2:5, :, 8] == 0) and np.all(
                    d[:, 4, :, 6:] == [0.75, 13, 0, 0]
                )
                if n != 3:
                    assert np.array_equal(d[:50, 3], d[:50, 4])
                standing_diff = np.maximum(
                    standing_diff, abs(d[:50, 3] - d[:50, 4]).max((0, 1))
                )
                assert not standing_diff[6:].any()
                p = d[:, 2:5, :, 6:]
                assert (p >= [0.199999, 6, -np.pi - 1e-6, -0.25]).all() and (
                    p <= [1.300001, 20, np.pi + 1e-6, 0.25]
                ).all()
            count += 1
    assert len(list(Path("raw").glob("*.npz"))) == count == 55 and trauma == 20
    return dict(
        weights=weights,
        open_loop=eq,
        peak_bytes=peak,
        batches=count,
        injury=trauma,
        backward=0,
        autograd_grad=0,
        nonfinite=0,
        freeze_byte_mismatches=0,
        b3b_max_abs=diffs,
        standing_first50_max_abs=standing_diff.tolist(),
        local=[32, 32],
        global_K=64,
        H=6,
    )


if __name__ == "__main__":
    Path("results/audit.json").write_text(json.dumps(audit(), indent=2))

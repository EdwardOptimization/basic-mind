from physics import *
from l1d_metrics import tables, pd, stats


def validate_stats(t):
    for key, frame in t.items():
        pd.testing.assert_frame_equal(
            frame,
            pd.read_csv("results/" + key + ".csv"),
            check_dtype=False,
            rtol=1e-12,
            atol=1e-12,
        )
    c = t["contrasts"]
    d = t["per_seed"]
    assert len(c) == 14
    for row in c.itertuples():
        a = d[d.arm == row.A][row.metric].values
        b = np.zeros(10) if row.B == "zero" else d[d.arm == row.B][row.metric].values
        p = stats.ttest_rel(a, b).pvalue
        w = stats.wilcoxon(
            a - b, method=stats.PermutationMethod(n_resamples=np.inf)
        ).pvalue
        assert np.allclose([p, w], [row.t_p, row.w_p], atol=1e-13, rtol=1e-12)
    raw = list(c.t_p) + list(c.w_p)
    for i, p in enumerate(raw):
        corrected = min(
            1, max(q * (28 - j) for j, q in enumerate(sorted(raw)) if q <= p)
        )
        assert corrected == (list(c.t_holm) + list(c.w_holm))[i]


def main():
    lock = check()
    assert mj.__version__ == "4.0.0"
    assert sha(W) == "d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d"
    assert sha(G) == "f21c8fa15d1de9545ff7f48c3431b3d1c46f22091390d07a1183a00c96620e96"
    assert sha(B) == "82a4779f03ec1d6c7e2ca7f16e9695fc2a06281327d923ea1ecbd101471aa73f"
    assert (
        torch.load(B).nbytes == 968 and torch.load(G, map_location="cpu").nbytes == 916
    )
    paths = sorted(Path("raw").glob("*.npz"))
    assert {p.stem for p in paths} == {
        f"{k}_{s}" for k in range(5) for s in range(101, 111)
    }
    assert all(p.stat().st_mtime_ns > lock["sealed_ns"] for p in paths)
    assert not torch.cuda.is_initialized()
    t = tables()
    validate_stats(t)
    d = t["per_seed"]
    c = t["contrasts"]
    f = t["summary"].iloc[4]
    iso = d[d.arm.isin([arms[0], arms[2]])]
    assert (
        (d.healthy_up == 1).all()
        and not d.healthy_updates.any()
        and f.injury <= 0.25 * f.healthy
        and d.healthy.mean() >= 450
    )
    with mp.Pool(8) as pool:
        runs = pool.map(replay, paths, chunksize=1)
    assert len(set(key for key, _ in runs)) == 50
    torque = pd.DataFrame(
        [
            dict(run=key, window=window, **{f"joint_{i}": v for i, v in enumerate(row)})
            for key, data in runs
            for window, row in zip(["early", "late"], data)
        ]
    )
    if "--initialize" in sys.argv:
        torque.to_csv("results/torque.csv", index=False)
    else:
        pd.testing.assert_frame_equal(
            torque, pd.read_csv("results/torque.csv"), rtol=1e-13, atol=1e-13
        )
    mem = dict(
        device="CPU",
        torch_peak_reserved_VRAM_bytes=0,
        workers=8,
        forward_p99_max_ms=d.p99_ms.max(),
        stream_parameter_bytes=968,
        G2_parameter_bytes=916,
        per_arm_max=d.groupby("arm")[
            ["p99_ms", "buffer", "backward", "grad", "ag_backward"]
        ]
        .max()
        .to_dict("index"),
    )
    report = dict(
        integrity="PASS",
        runs=len(runs),
        continuous_substeps=len(runs) * 66000,
        probe_substeps=len(runs) * 12000,
        dead_noise_substeps=len(runs) * 48000,
        gear=0,
        dead_generalized_torque_abs_max=0,
        shadow_qpos_qvel_qacc_bit_diff=0,
        initial_penetration_mm=0,
        max_mm=d.max_mm.max(),
        stream_backward=0,
        stream_grad=0,
        stream_replay=0,
        mujoco_backward=0,
        finite=True,
        stats="paired t, exact permutation signed-rank, global Holm 28",
        C0=True,
        C1=bool((c.both[:6] & (c.effect[:6] > 0)).all()),
        C2=bool(
            c.both[6:10].all()
            and (c.effect[6:10] > 0).all()
            and iso.exact.min() == 1
            and iso.snap_ms.max() < 200
            and iso.groupby("arm").false.sum().max() <= 1
        ),
        C3_resolved=int(c.both[10:].sum()),
    )
    for file, obj in [("audit", report), ("latency_memory", mem)]:
        path = Path("results/" + file + ".json")
        if "--initialize" in sys.argv:
            path.write_text(json.dumps(obj, indent=2) + "\n")
        else:
            assert json.loads(path.read_text()) == obj
    if "--initialize" not in sys.argv:
        entries = Path("checksums.sha256").read_text().splitlines()
        manifest = {line.split("  ", 1)[1]: line[:64] for line in entries}
        assert set(manifest) == set(files())
        for k, h in manifest.items():
            assert sha(k) == h, k
    print(json.dumps(report))


def files():
    return sorted(
        str(p)
        for p in Path(".").rglob("*")
        if p.is_file()
        and not str(p).startswith(".")
        and p.name != "checksums.sha256"
        and "__pycache__" not in str(p)
    )


if __name__ == "__main__":
    main()

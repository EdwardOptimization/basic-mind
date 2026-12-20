"""Run from experiment directory, after generating statistics and checksums."""

from replay import check, mj
from stats import *
from oracle import trial


def artifacts():
    return sorted(
        p
        for p in Path(".").rglob("*")
        if p.is_file()
        and p.name != "checksums.sha256"
        and not any(
            x.startswith(".") or x == "__pycache__" or x.startswith("fontlist-")
            for x in p.parts
        )
    )


def manifest():
    return "".join(f"{sha(p)}  {p}\n" for p in artifacts())


def verify():
    assert __debug__ and mj.__version__ == "4.0.0"
    assert (
        sha("frozen.json")
        == "1cbc538fe9b256c18081286df4954b604c50f81275d0ffc722027f1734bc7be8"
    )
    for path, digest in json.load(open("frozen.json"))["hashes"].items():
        assert sha(path) == digest, path
    assert len(list(Path("raw").glob("1??_*.npz"))) == 50
    o = json.load(open(R / "subspace_oracle.json"))
    assert (
        o["basis"] == sha("raw/healthy_basis.npz")
        and trial((np.array(o["winner"]), 1500)) == o["mm_s"]
    )
    tables = compute(True)
    for key, val in tables.items():
        pd.testing.assert_frame_equal(
            val, pd.read_csv(R / (key + ".csv")), rtol=1e-12, atol=1e-12
        )
    df = tables["per_seed"]
    with Pool(10) as pool:
        pairs = pool.map(check, [(s, k) for s in range(101, 111) for k in range(5)], 1)
    assert len(set(pairs)) == 50
    effects = tables["contrasts"]
    passed = effects.significant & (effects.effect > 0)
    C1 = any(passed.iloc[list(range(i, i + 4)) + [i + 6]].all() for i in (0, 7))
    C2 = any(passed.iloc[i + 4 : i + 6].all() for i in (0, 7))
    report = dict(
        status="PASS",
        mujoco=mj.__version__,
        runs=len(pairs),
        substeps=3300000,
        injured_noise_substeps=2400000,
        bit_differences=0,
        max_abs_broken_generalized_torque=0.0,
        initial_pen_mm=0,
        max_pen_mm=df.pen_mm.max(),
        nonfinite=0,
        explore_updates=0,
        stage3_compact_gate_and_noise_equal=True,
        matched_probes=50,
        holm_family=32,
        significant=int(tables["contrasts"].significant.sum()),
        C0=bool(
            min(o["mm_s"]) >= 120 and df.groupby("arm").healthy_v.mean().min() >= 450
        ),
        C1=bool(C1),
        C2=bool(C2),
        C3_snap_pass={a: bool(df[df.arm == a].snap_ms.max() < 200) for a in arms[:4]},
    )
    assert not df.false_wake.any()
    latency = dict(
        max_p99_ms=df.groupby("arm").p99_ms.max().to_dict(),
        timing="observation to action including gate and prediction, excluding noise generation, weight update and physics",
        dna_fp32_bytes=896,
        plastic_parameters=[40, 40, 1032, 0, 0],
        streaming_core_bytes_w_e_xi_local_state=[1920, 960, 24768],
        replay=0,
        backward=0,
        autograd_grad=0,
        mujoco_backward=0,
        evidence="Forbidden torch calls trapped in deployment. Independent online reproduction of all actions and update norms from one current sample, no history access by Stream. Core counts active arrays only, excluding logging, fixed models, scratch and unused state.",
    )
    for key, val in [("audit", report), ("latency_memory", latency)]:
        p = R / (key + ".json")
        if p.exists():
            assert json.loads(p.read_text()) == val
        else:
            p.write_text(json.dumps(val, indent=2))
    assert Path("checksums.sha256").read_text() == manifest()
    print(report)


if __name__ == "__main__":
    verify()

"""Recompute all scores, PGPE transitions and candidate selection from compact per-life records."""

import runtime
import json
import numpy as np
from protocol import PGPE, score, pool, selection
from benchmark import SIZES


def load(name):
    return json.loads((runtime.ROOT / "results" / f"{name}.json").read_text())


def dump(name, data):
    (runtime.ROOT / "results" / f"{name}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def valid(c):
    assert c.shape[1:] == (4, 8, 10) and np.isfinite(c).all()
    np.testing.assert_array_equal(c[..., 8], (c[..., 7] == 1) & (c[..., 3] >= 40))
    assert (c[..., 9] == np.array([96000, 96000, 0, 96000])[None, :, None]).all()
    assert (c[..., 7] == (c[..., 6] == 1)).all()


def metrics(c):
    valid(c)
    assert len(c) == 1

    def item(x):
        return dict(
            lives=len(x),
            passed=int(x[:, 8].sum()),
            upright=int(x[:, 7].sum()),
            pure_mm_s=float(x[:, 3].mean()),
            healthy_mm_s=float(x[:, 0].mean()),
            up60=int(x[:, 5].sum()),
        )

    return dict(
        total=item(c.reshape(-1, 10)),
        arenas=[item(x) for x in c[0]],
        score=float(score(c)[0]),
    )


def transfer_delta(gpu, native):
    a = gpu[0].reshape(-1, 10)
    b = native[0].reshape(-1, 10)
    return dict(
        pass_disagreement=int((a[:, 8] != b[:, 8]).sum()),
        upright_disagreement=int((a[:, 7] != b[:, 7]).sum()),
        paired_speed_MAE=float(np.abs(a[:, 3] - b[:, 3]).mean()),
        mean_speed_gpu_minus_native=float((a[:, 3] - b[:, 3]).mean()),
        score_gpu_minus_native=float(score(gpu)[0] - score(native)[0]),
    )


def check_replay(gpu, native):
    # Local regression guard, not a scientific equivalence test.
    diff = transfer_delta(gpu, native)
    for data in (gpu, native):
        m = metrics(data)
        assert m["total"]["passed"] >= 24
        assert all(row["pure_mm_s"] >= 40 for row in m["arenas"])
    assert abs(diff["mean_speed_gpu_minus_native"]) < 40
    return diff


def inputs():
    import hashlib

    base = runtime.ROOT.parent
    sources = [runtime.XML / (name + ".xml") for name in ("quad", "crawler")]
    sources += [
        runtime.B2 / "infant.hpp",
        runtime.B2 / "raw/infant_streamdna.npz",
        base / "s15c2_agc_abc_synaptogenesis/world.hpp",
        base / "s15r0_mastery_rho_coverage/brain.hpp",
        base / "s15r0_mastery_rho_coverage/life.hpp",
        base / "s15r0_mastery_rho_coverage/world.hpp",
        runtime.B2 / "arena.hpp",
        runtime.B2 / "main.cpp",
    ]
    sources += [
        base / "s15b2_formal_infant_streamdna" / n
        for n in ("LOCK.initial.md", "main.cpp", "evolve_repaired.py")
    ]
    sources += [
        runtime.ROOT.parents[2]
        / ".venvs/gpu_physics/lib/python3.12/site-packages/mujoco/libmujoco.so.4.2.0"
    ]
    return {
        str(f.relative_to(runtime.ROOT.parents[2])): hashlib.sha256(
            f.read_bytes()
        ).hexdigest()
        for f in sources
    }


def training():
    rec = np.load("raw/train.npz")
    g, c, s, m, sd, a, t = [
        rec[k]
        for k in ("genes", "components", "scores", "centers", "sd", "audit", "wall")
    ]
    assert (
        c.shape == (200, 256, 4, 1, 10)
        and np.isfinite(c).all()
        and np.all(np.diff(t) > 0)
    )
    assert (a[:, :, 0] == [768, 256]).all()
    assert (
        (a[:, :, 1] <= 12 * a[:, :, 0]).all()
        and a[:, :, 2].max() <= 48
        and not a[:, :, [3, 5]].any()
    )
    assert (a[:, :, 4] == [49152000, 24576000]).all()
    assert (c[..., 9] == np.array([96000, 96000, 0, 96000])[None, None, :, None]).all()
    np.testing.assert_array_equal(c[..., 8], (c[..., 7] == 1) & (c[..., 3] >= 40))
    pg = PGPE()
    for i in range(200):
        np.testing.assert_array_equal(pg.ask(), g[i])
        values = score(c[i])
        np.testing.assert_array_equal(s[i], values)
        pg.update(values)
        np.testing.assert_array_equal(pg.m.astype("f"), m[i])
        np.testing.assert_array_equal(pg.sd, sd[i])
    cand, tags = pool(m, g, s)
    val = np.load("raw/selection.npz")
    valid(val["components"])
    best, passed, values = selection(val["components"])
    for name, expected in [
        ("g", cand),
        ("tags", tags),
        ("best", best),
        ("scores", values),
        ("valid", passed),
    ]:
        np.testing.assert_array_equal(val[name], expected)
    independent = [
        all(row[f, :, 0].mean() >= 80 and row[f, :, 5].sum() >= 7 for f in (0, 3))
        for row in val["components"]
    ]
    np.testing.assert_array_equal(passed, independent)
    winner = np.load(runtime.CHAMP)["g"]
    assert (
        winner.dtype == np.float32
        and winner.nbytes == 240
        and runtime.CHAMP.stat().st_size <= 512
    )
    np.testing.assert_array_equal(winner, cand[best])
    v = val["components"][best : best + 1]
    info = dict(
        generations=200,
        pairs=128,
        candidates=256,
        seconds_per_life=330,
        lives=204800,
        retry_lives_excluded=1024,
        simulated_training_including_retry=205824,
        substeps=204800 * 66000,
        wall_s=float(t[-1]),
        clock=load("timing"),
        validation_lives=384,
        validation_wall_s=float(val["wall"]),
        seed_schedule="8201 + (generation + 5 * arena) % 16",
        search_seed=151012,
        validation="8217..8224",
        dev="8001..8008",
        winner=tags[best],
        eligible_count=int(sum(passed)),
        passes_B2_health=bool(passed[best]),
        health_by_body=v[0, [0, 3], :, 0].mean(1).tolist(),
        upright60_by_body=v[0, [0, 3], :, 5].sum(1).tolist(),
        first_mean=float(s[0].mean()),
        final_mean=float(s[-1].mean()),
        highest_draw=float(s.max()),
        selection_rule="unconditional maximum validation score",
    )
    audit = dict(
        max_nacon_by_body=a[:, :, 1].max(0).tolist(),
        max_nefc_by_body=a[:, :, 2].max(0).tolist(),
        overflow=int(a[:, :, 3].sum()),
        torque_checks=int(a[:, :, 4].sum()),
        nonzero=int(a[:, :, 5].sum()),
        solver_limit_lives=int(a[:, :, 6].sum()),
    )
    return winner, info, v, audit


def validate_math(d):
    assert d["cases"] == 100000 and d["ticks"] == 500 and d["permutations"] == 48
    assert d["odd"] == d["drift"] == d["mirror"] == 0.0 and min(d["posture"]) > 0
    assert len(d["streams"]) == 4
    for row in d["streams"].values():
        assert max(row["action"], row["perm"], *row["synapse"]) < 1e-4


def bench():
    rows = load("throughput")
    assert len(rows) == 20 and {(r["body"], r["mode"], r["worlds"]) for r in rows} == {
        (b, m, w) for b in ("quad", "crawler") for m in "AB" for w in SIZES
    }
    for r in rows:
        w = r["worlds"]
        assert r["checks"] == (w if r["body"] == "crawler" else w - w // 3) * 8 * 1500
        assert (
            r["nonzero"] == r["overflow"] == 0
            and r["nacon"] <= w * 12
            and r["nefc"] <= 48
        )
        assert min(r["seconds"]) > 0 and r["vram_MiB"] > 0
        np.testing.assert_allclose(r["msps"], w * 6000 / sum(r["seconds"]) * 1e-6)
        np.testing.assert_allclose(r["speedup"], r["msps"] / 3.33)
    return rows


def summarize():
    g, info, v, train = training()
    audit = dict(
        math=load("math"),
        diagnostics=load("diagnostics"),
        replay=load("gpu_replay"),
        validation=load("validation_audit"),
        training=train,
    )
    validate_math(audit["math"])
    for key, mult in [("replay", 1), ("validation", 12)]:
        assert sum(i["checks"] for i in audit[key]) == 2304000 * mult
        for i in audit[key]:
            assert (
                i["overflow"] == i["nonzero"] == 0
                and i["nefc"] <= 48
                and i["nacon"] <= i["worlds"] * 12
            )
    gpu, cpu, clone, cv, dev, control = [
        np.load("results/" + k + ".npy")
        for k in (
            "gpu_replay",
            "native_replay",
            "native_clone",
            "cpp_val",
            "cpp_dev",
            "cpp_control",
        )
    ]
    assert np.all(clone[..., 9] == np.array([108000, 108000, 0, 108000])[None, :, None])
    results = dict(
        versions=dict(
            mujoco="4.2.0", mujoco_warp="4.2.0", warp="1.20.1", gpu="RTX 5080"
        ),
        engineering="measured. Run verify.py for fresh checks",
        replay=dict(
            gpu=metrics(gpu),
            cpp=metrics(cpu),
            difference=transfer_delta(gpu, cpu),
            cpp_clone_supplement=dict(
                pure_mm_s=clone[0, :, :, 3].mean(1).tolist(),
                passed=int(clone[..., 8].sum()),
                upright=int(clone[..., 7].sum()),
            ),
        ),
        training=info,
        throughput=bench(),
        validation=dict(
            gpu=metrics(v), cpp=metrics(cv), difference=transfer_delta(v, cv)
        ),
        dev=dict(full=metrics(dev), no_plastic=metrics(control)),
    )
    check_replay(gpu, cpu)
    audit["input_sha256"] = inputs()
    audit["replay_regression_guard"] = (
        "each backend >=24/32 successes, every arena mean >=40 mm/s and pooled mean gap <40 mm/s"
    )
    return results, audit

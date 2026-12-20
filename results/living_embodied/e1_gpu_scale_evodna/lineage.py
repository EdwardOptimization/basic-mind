"""CPU recomputation of training eligibility, mirrored updates, archive and winner."""

from pathlib import Path
import csv
import numpy as np
from sim import decode, schedule
from policy import GEN, POP


def independently_rank(a):
    score = (
        0.68 * a[:, :, 6]
        + 0.22 * a[:, :, 8]
        + 0.1 * a[:, :, 17]
        + 2 * a[:, :, 7]
        + a[:, :, 13] / 4
    )

    def combine(x):
        return (x.mean(axis=1) + np.median(x, axis=1)) / 2

    fit = combine(score)
    if a.shape[1] == 4:
        fit = fit * 0.65 + combine(score[:, :2]) * 0.35
    failed = np.any(a[:, :, [1, 2, 3, 5, 10, 11, 18]] != 0, axis=(1, 2)) | np.any(
        (a[:, :, 4] > 200) | (a[:, :, 12] <= 0), axis=1
    )
    fit[failed] = -np.inf
    return fit


def check_lineage():
    root = Path("raw/generations")
    archive = []
    with open("results/primary.csv") as f:
        records = list(csv.DictReader(f))
    assert len(records) == GEN + 1 == 161
    for g, rec in enumerate(records):
        assert int(rec["generation"]) == g and int(rec["lives"]) == g * 192
        if g:
            raw = np.load(root / f"{g:03}.npz")
            seeds, cfg = schedule(g)
            np.testing.assert_array_equal(raw["seeds"], seeds)
            np.testing.assert_array_equal(raw["cfg"], cfg)
            assert all(1 <= s <= 16 for s in seeds) and set(cfg[:, 0]) <= {
                2,
                8,
                10,
                32,
                128,
                130,
                40,
            }
            eps = raw["epsilon"]
            a = raw["metrics"]
            assert eps.shape == (48, 52) and a.shape == (48, 4, 20)
            np.testing.assert_array_equal(eps[:24], -eps[24:])
            np.testing.assert_allclose(
                raw["dna"], decode(center + sd * eps), atol=2e-6, rtol=1e-6
            )
            assert (
                np.isfinite(a).all()
                and not a[:, :, [11, 18]].any()
                and a[:, :, 19].max() < 1.0e-6
            )
            ranks = independently_rank(a)
            n = np.isfinite(ranks).sum()
            assert n == int(rec["feasible"])
            if n:
                assert abs(ranks.max() - float(rec["best"])) < 1e-8
                assert (
                    abs(
                        np.median(ranks[np.isfinite(ranks)])
                        - float(rec["robust_median"])
                    )
                    < 1e-8
                )
                archive.append(raw["dna"][ranks.argmax()])
                n = min(12, n)
                z = eps[np.argsort(-ranks)[:n]].astype(float)
                weight = np.log((n + 0.5) / np.arange(1, n + 1))
                weight /= weight.sum()
                dw = weight @ z
                vel = 0.82 * vel + 0.073 * dw / max(1e-8, np.linalg.norm(dw))
                vel *= min(1, 0.16 / np.linalg.norm(vel))
                next_c = (center + vel).clip(-3, 3)
                next_s = (
                    sd * np.exp(0.065 * (weight @ (z * z - 1)).clip(-1, 1) - 0.002)
                ).clip(0.06, 0.60)
            else:
                next_c, next_s = center, sd
            np.testing.assert_allclose(vel, raw["velocity"], atol=2e-6)
            vel = raw["velocity"].astype(float)
        else:
            next_c, next_s, vel = np.zeros(52), np.full(52, 0.36), np.zeros(52)
        track = np.load(root / f"v{g:03}.npz")
        center, sd = track["center"], track["sd"]
        np.testing.assert_allclose(next_c, center, atol=2e-6)
        np.testing.assert_allclose(next_s, sd, atol=2e-6)
        np.testing.assert_array_equal(decode(center), track["dna"])
        if g % 4 == 0:
            archive.append(track["dna"])
        v = track["metrics"]
        assert v.shape == (8, 20) and not v[:, [11, 18]].any()
        np.testing.assert_allclose(
            [
                float(rec[k])
                for k in "validation_pure validation_median validation_late validation_falls sigma_min sigma_mean sigma_max".split()
            ],
            [
                v[:, 6].mean(),
                np.median(v[:, 6]),
                v[:, 8].mean(),
                v[:, 10].sum(),
                sd.min(),
                sd.mean(),
                sd.max(),
            ],
            atol=2e-6,
        )
    arena = np.load("raw/tournament.npz")
    np.testing.assert_array_equal(arena["dna"], np.stack(archive))
    assert arena["metrics"].shape == (len(archive), 16, 20)
    score = independently_rank(arena["metrics"])
    assert not np.isfinite(score).any() and int(arena["chosen"]) == -1
    statistics = {
        "primary_generations": GEN,
        "primary_updates": sum(int(r["feasible"]) > 0 for r in records),
        "primary_lives": GEN * POP * 4,
        "primary_tournament": len(archive) * 16,
    }

    def safe(a):
        return (a[:, [1, 2, 3, 10, 11, 18]] == 0).all(1)

    init = []
    prefixes = 0
    complete = 0
    feasibility = np.load("raw/feasibility.npz")
    assert not np.isfinite(independently_rank(feasibility["a"])).any()
    complete += feasibility["a"].shape[0] * 2
    for kind in ("filter", "refine"):
        for i in range(8):
            f = np.load(f"raw/{kind}{i}.npz")
            before, after = (f["b"], f["a"]) if kind == "filter" else (f["a"], f["b"])
            assert len(before) == len(f["Z"])
            j = np.flatnonzero(safe(before))
            np.testing.assert_array_equal(f["j"], j)
            k = j[safe(after)]
            np.testing.assert_array_equal(f["k"], k)
            assert f["metrics"].shape == (len(k), 2, 20)
            prefixes += len(before) + len(after)
            complete += len(k) * 2
            passed = np.isfinite(independently_rank(f["metrics"]))
            init.extend(f["Z"][k[passed]])
    initial = np.load("raw/initial.npz")
    np.testing.assert_array_equal(initial["z"], np.stack(init))
    ranks = independently_rank(initial["metrics"])
    assert len(init) == 8 and np.isfinite(ranks).sum() == 7
    statistics.update(
        screening_prefixes=prefixes,
        screening_full=complete,
        training_recheck=len(init) * 16,
    )
    archive = list(decode(np.stack(init)))
    next_c = init[ranks.argmax()]
    next_s = np.r_[np.full(17, 0.018), np.full(35, 0.09)]
    vel = np.zeros(52)
    others = [i for i in range(1, 17) if i != 4]
    with open("results/continuation.csv") as f:
        more = list(csv.DictReader(f))
    assert len(more) == 65
    root = Path("raw/extra")
    for g, rec in enumerate(more):
        assert int(rec["generation"]) == 160 + g and int(rec["lives"]) == 30720 + 96 * g
        if g:
            raw = np.load(root / f"{g:03}.npz")
            np.testing.assert_array_equal(raw["seeds"], [4, others[(g - 1) % 15]])
            eps = raw["epsilon"]
            np.testing.assert_array_equal(eps[:24], -eps[24:])
            np.testing.assert_allclose(
                raw["dna"], decode(center + sd * eps), atol=2e-6, rtol=1e-6
            )
            a = raw["metrics"]
            assert (
                a.shape == (48, 2, 20)
                and not a[:, :, [11, 18]].any()
                and a[:, :, 19].max() < 1.0e-6
            )
            ranks = independently_rank(a)
            n = np.isfinite(ranks).sum()
            assert n == int(rec["feasible"])
            if n:
                assert abs(ranks.max() - float(rec["best"])) < 1e-8
                assert (
                    abs(
                        np.median(ranks[np.isfinite(ranks)])
                        - float(rec["robust_median"])
                    )
                    < 1e-8
                )
                archive.append(raw["dna"][ranks.argmax()])
                n = min(8, n)
                z = eps[np.argsort(-ranks)[:n]].astype(float)
                weight = np.log((n + 0.5) / np.arange(1, n + 1))
                weight /= weight.sum()
                dw = weight @ z
                vel = 0.77 * vel + 0.36 * dw / max(1e-8, np.linalg.norm(dw))
                vel *= min(1, 0.65 / np.linalg.norm(vel))
                next_c = center + sd * vel
                next_s = (
                    sd * np.exp(0.05 * (weight @ (z * z - 1)).clip(-1, 1) - 0.004)
                ).clip(0.002, 0.2)
            else:
                next_c, next_s = center, sd
            np.testing.assert_allclose(vel, raw["velocity"], atol=2e-6)
            vel = raw["velocity"].astype(float)
        track = np.load(root / f"v{g:03}.npz")
        center, sd = track["center"], track["sd"]
        np.testing.assert_allclose(next_c, center, atol=2e-6)
        np.testing.assert_allclose(next_s, sd, atol=2e-6)
        np.testing.assert_array_equal(decode(center), track["dna"])
        if g and g % 4 == 0:
            archive.append(track["dna"])
        v = track["metrics"]
        assert v.shape == (8, 20) and not v[:, [11, 18]].any()
        np.testing.assert_allclose(
            [
                float(rec[k])
                for k in "validation_pure validation_median validation_late validation_falls sigma_min sigma_mean sigma_max".split()
            ],
            [
                v[:, 6].mean(),
                np.median(v[:, 6]),
                v[:, 8].mean(),
                v[:, 10].sum(),
                sd.min(),
                sd.mean(),
                sd.max(),
            ],
            atol=2e-6,
        )
    arena = np.load("raw/second.npz")
    np.testing.assert_array_equal(arena["dna"], np.stack(archive))
    np.testing.assert_array_equal(arena["metrics"][:8], initial["metrics"])
    score = independently_rank(arena["metrics"])
    choice = score.argmax()
    assert np.isfinite(score[choice]) and choice == arena["chosen"]
    np.testing.assert_array_equal(archive[choice], np.load("raw/evo_dna.npz")["dna"])
    np.testing.assert_array_equal(
        arena["metrics"][choice], np.load("raw/ablation_full.npy")
    )
    statistics.update(
        extra_generations=64,
        extra_updates=sum(int(r["feasible"]) > 0 for r in more),
        extra_lives=64 * 96,
        extra_tournament=len(archive) * 16,
        eligible=int(np.isfinite(score).sum()),
        tracking=(GEN + 1 + 65 + 1) * 8,
        selected_index=int(choice),
    )
    return statistics

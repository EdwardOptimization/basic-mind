#!/usr/bin/env ../../../.venvs/gpu_physics/bin/python
"""From the experiment directory, use ../../../.venvs/gpu_physics/bin/python -B verify.py."""

import sys, os
from pathlib import Path

sys.dont_write_bytecode = True
os.chdir(Path(__file__).resolve().parent)
python = Path("../../../.venvs/gpu_physics/bin/python").absolute()
if Path(sys.prefix).resolve() != python.parent.parent.resolve():
    os.execv(str(python), [str(python), "-B", __file__])
if not __debug__:
    raise RuntimeError("assertions required")
import runtime
import numpy as np
import csv, json
from collections import Counter
import pipeline as p
from gates import gates
from analysis import tables, metrics, contrasts


def read(name):
    return json.loads(Path(name).read_text())


def rows(name):
    with open("results/" + name + ".csv") as f:
        return list(csv.DictReader(f))


def close(x, y, atol=1e-12):
    np.testing.assert_allclose(x, y, rtol=0, atol=atol)


def peak(data):
    return max(np.max(x) for x in data["p99_ms"].values())


def history():
    from train import PGPE

    z = np.load("raw/evolution.npz")
    hist = z["hist"]
    assert hist.shape == (75, 4, 4, 2, 256, 2, 3) and np.isfinite(hist).all()
    assert (
        np.all((hist[..., 0] >= 0) & (hist[..., 0] <= 2)) and (hist[..., 1:] >= 0).all()
    )
    log = read("raw/timing.json")
    assert "RTX 5080" in log["device"] and len(log["gens"]) == 75
    csvrows = rows("evolution")
    assert len(csvrows) == 600
    pg = PGPE()
    overflow = 0
    for g, t in enumerate(log["gens"], 1):
        assert g == t["gen"] and t["L"] == 180
        for name, W, J in [("quad", 12288, 48), ("crawler", 4096, 40)]:
            w, n, e, bad, disc, leaks, limit = t[name]
            assert (
                w == W and 0 < n <= 6 * w and 0 < e <= J and not (bad or disc or leaks)
            )
            overflow += limit
        pg.draw(g)
        h = hist[g - 1].astype("d")
        score = 2 * h[..., :2].sum(-1).mean((0, 4))
        pg.update(g, score)
        close(pg.mean, z["means"][g - 1], 0)
        for a, r in np.ndindex(4, 2):
            row = csvrows[(g - 1) * 8 + 2 * a + r]
            assert (
                row["arm"] == p.arms[a]
                and int(row["rep"]) == r
                and int(row["gen"]) == g
            )
            y = score[a, r]
            part = h[:, a, r]
            close(
                [
                    float(row[k])
                    for k in [
                        "search_sigma",
                        "mean",
                        "best",
                        "U",
                        "K",
                        "mean_sigma",
                        "champion_sigma",
                        "champion_draw",
                        "seconds",
                        "Msteps_s",
                        "L",
                    ]
                ],
                [
                    pg.sigma,
                    y.mean(),
                    y.max(),
                    *part[..., :2].mean((0, 1, 2)),
                    np.sqrt(part[..., 2].mean()),
                    np.sqrt(part[:, y.argmax(), :, 2].mean()),
                    y.argmax(),
                    t["seconds"],
                    t["Msteps_s"],
                    180,
                ],
            )
    for k, v in [("origin", pg.origin), ("candidates", pg.panel)]:
        assert np.array_equal(z[k], v)
    assert not pg.panel[:2, :, :, 60:].any()
    return dict(
        lives=int(hist[..., 0].size),
        seconds=log["evolution_s"],
        solver_limit_worlds=overflow,
        device=log["device"],
        generations=75,
    )


def validate(scores):
    val = 2 * scores[..., :2].sum(-1).mean((-1, -2))
    winners = val.argmax(axis=1)
    genes = p.loadgenes()
    assert len(set(map(p.digest, genes))) == 4
    orig = np.load("raw/evolution.npz")["origin"]
    sheet = rows("selection")
    assert len(sheet) == 32
    panel = p.panel()
    for a, c in np.ndindex(4, 8):
        row = sheet[a * 8 + c]
        r, j = divmod(c, 4)
        assert row["arm"] == p.arms[a] and row["type"] == ("mean" if j < 3 else "draw")
        g, d = (55 + 10 * j, -1) if j < 3 else orig[a, r]
        close(
            [
                float(row[k])
                for k in [
                    "index",
                    "rep",
                    "gen",
                    "draw",
                    "mean_U",
                    "mean_K",
                    "score",
                    "frozen",
                ]
            ],
            [
                c,
                r,
                g,
                d,
                *scores[a, c, :, :, :2].mean((0, 1)),
                val[a, c],
                int(c == winners[a]),
            ],
        )
    for a, i in enumerate(winners):
        x = genes[a]
        assert x.dtype == "f" and x.nbytes == (240 if a < 2 else 832)
        assert (
            np.array_equal(x, panel[a, i, : len(x)])
            and p.digest(x) in Path("LOCK.md").read_text()
        )
        assert np.load(f"raw/arm{p.arms[a]}.npz")["index"] == i
    return winners.tolist()


def observer(rec, scores):
    up = rec[..., 3]
    assert np.isin(up, [0, 1]).all() and (rec[..., 10] == 1).all()
    close(scores[..., 0], up.mean(-1) + up.all(-1))
    z = rec[..., :3]
    cmd = rec[..., 11:14]
    assert np.linalg.norm(cmd, axis=-1).max() < 1.20000000001
    assert np.linalg.norm(z, axis=-1).max() < 3.00000000001
    success = up * np.exp(-np.square(z - cmd).sum(-1) / 0.245)
    prev = np.zeros_like(success[..., 0])
    for t in range(330):
        prev = 0.90 * prev + 0.10 * success[..., t]
        close(prev, rec[..., t, 4])
    close(rec[..., 14], rec[..., 4], 0)
    close(scores[..., 1], (rec[..., 165:, 4] * rec[..., 165:, 5]).mean(-1))
    # Rebuild the point sets without borrowing the native Cholesky code.
    paths = z.reshape(-1, 330, 3)
    valid = up.reshape(-1, 330)
    centers = np.zeros((len(paths), 24, 3))
    count = np.ones(len(paths), int)
    volume = np.zeros(len(paths))
    V = rec[..., 5].reshape(-1, 330)
    M = rec[..., 6].reshape(-1, 330)
    for t in range(330):
        i = np.flatnonzero((count < 24) & (valid[:, t] > 0))
        dist = np.square(centers[i] - paths[i, t, None]).sum(-1)
        i = i[dist.min(1) > 0.1225]
        centers[i, count[i]] = paths[i, t]
        count[i] += 1
        for m in np.unique(count[i]):
            j = i[count[i] == m]
            X = centers[j, :m]
            X = X - X.mean(1, keepdims=True)
            volume[j] = (
                np.log2(
                    np.linalg.eigvalsh(
                        np.eye(3) + X.transpose(0, 2, 1) @ X / (m * 0.1225)
                    )
                ).sum(-1)
                / 2
            )
        assert np.array_equal(count, M[:, t])
        close(volume, V[:, t])
    assert not scores[..., 2].any()


def confirm_blind(rec, P, scores):
    for i, j in [(0, 4), (3, 5)]:
        assert np.array_equal(rec[i, :, :, :60], rec[j, :, :, :60])
    assert np.array_equal(P[..., 0:7], P[..., 49:56])
    assert np.array_equal(P[5, ..., 71:83], P[5, ..., 83:95])
    assert np.array_equal(P[..., 45], (P[..., 44] == 1) & (P[..., 42] >= 40))
    assert (P[..., 70] >= 0).all()
    cuts = np.array([2, 2, 0, 2, 4])
    assert (scores[..., 3] == cuts * 48000).all()
    assert (P[..., 46:49] == cuts[:, None] * np.array([4800, 6000, 2400])).all()
    for seg, targets in [
        (P[..., :42], np.repeat(np.eye(3), 2, 0) * np.tile([1, -1], 3)[:, None]),
        (P[..., 49:70], [[1, 0, 0], [0, 0, 0], [-1, 0, 0]]),
    ]:
        arr = seg.reshape(6, 32, 5, -1, 7)
        v = arr[..., :3]
        norm = np.linalg.norm(v, axis=-1)
        close(arr[..., 3], (v * targets).sum(-1) / np.where(norm == 0, 1, norm))
        close(arr[..., 4], np.linalg.norm(v - targets, axis=-1))
        assert np.array_equal(arr[..., 6], (arr[..., 5] > 0) & (arr[..., 4] <= 0.45))
    expect, summary = tables(rec, P)
    for name, data in expect.items():
        got = rows(name)
        assert len(got) == len(data)
        for d, e in zip(got, data):
            assert list(d) == list(e) and all(d[k] == str(v) for k, v in e.items()), (
                name,
                d,
                e,
            )
    assert summary == read("results/summary.json") and summary["eigen"] == read(
        "results/w_rec_eigenvalues.json"
    )
    for a, dna in zip("CD", p.loadgenes()[2:]):
        b = dna.astype("d")
        W = 1.2 * np.tanh(0.5 * b[48:112]).reshape(8, 8)
        alpha = 0.04 + 0.94 / (1 + np.exp(-4 * np.tanh(0.5 * b[-8:])))
        J = np.diag(1 - alpha) + np.diag(alpha) @ W
        for k, m in [("W", W), ("J", J)]:
            z = summary["eigen"][a][k]["values"]
            roots = np.array([complex(x, y) for x, y, _ in z])
            for power in range(1, 9):
                close(
                    (roots**power).sum(),
                    np.trace(np.linalg.matrix_power(m, power)),
                    1.0e-8,
                )


def ranks_check(rec, P):
    # Separately reconstruct each contrast and count sign assignments by integer support.
    R = P[..., :42].reshape(6, 32, 5, 6, 7)
    X = [
        R[..., 6].sum((-1, -2)),
        R[..., 3].mean(-1).mean(-1),
        R[..., 4:, 3].mean(-1).mean(-1),
        P[..., 70].mean(-1),
        P[..., 45].sum(-1),
        P[..., 42].mean(-1),
        P[:, :, 4, 45],
        rec[..., 3].sum((-1, -2)),
        (rec[..., 269, 4] * rec[..., 269, 5]).mean(-1),
        rec[..., 60:70, 7].mean(-1).mean(-1) / rec[..., 50:60, 7].mean(-1).mean(-1),
    ]
    test = rows("paired_holm")
    ps = []
    for metric, x, den in zip(metrics, X, [30, 1, 1, 1, 5, 1, 1, 1650, 1, 1]):
        a, b, c, d, e, f = x
        for name, y in zip(
            contrasts,
            [
                (c + d - (a + b)) * 0.5,
                (b + d - (a + c)) * 0.5,
                (d - c) - (b - a),
                b - a,
                c - a,
                d - a,
                d - b,
                d - c,
                a - e,
                d - f,
            ],
        ):
            row = test[len(ps)]
            assert row["metric"] == metric and row["contrast"] == name
            close(float(row["mean_delta"]), y.mean() / den)
            values = [v for v in y if v != 0]
            mags = sorted(map(abs, values))
            ranks = [
                mags.index(abs(v)) + len(mags) - mags[::-1].index(abs(v)) + 1
                for v in values
            ]
            w = sum(r for r, t in zip(ranks, values) if t > 0)
            count = Counter({0: 1})
            for rank in ranks:
                count += Counter({k + rank: n for k, n in count.items()})
            tail = sum(
                n
                for k, n in count.items()
                if abs(2 * k - sum(ranks)) >= abs(2 * w - sum(ranks))
            )
            prob = tail / 2 ** len(ranks)
            close(
                [prob, w / 2, (sum(ranks) - w) / 2],
                [float(row[k]) for k in ["p_exact", "Wplus", "Wminus"]],
                0,
            )
            ps.append(prob)
    assert len(ps) == len(test) == 100
    idx = np.argsort(ps)
    adjusted = np.minimum(1, np.maximum.accumulate(np.sort(ps) * np.arange(100, 0, -1)))
    for i, v in zip(idx, adjusted):
        assert float(test[i]["p_holm"]) == v and int(test[i]["reject"]) == (v <= 0.05)
    return int((adjusted <= 0.05).sum())


def main():
    if Path("checksums.sha256").exists():
        p.check("checksums")
    p.check(
        "sources",
        "initial",
        "training",
        "native",
        "frozen",
        "champion",
        "stage2",
        "measured",
    )
    for name in ["quad", "crawler"]:
        assert (
            Path(f"raw/{name}.xml").read_bytes()
            == Path(f"../e3_scale500k_multimorph/raw/{name}.xml").read_bytes()
        )
    from paired_gate import paired, sidecheck
    import diagnose

    result = {"training": history()}
    original = diagnose.gates(True)
    for k in ["torque", "arms"]:
        assert original[k] == read("raw/diagnostic.json")[k]
    result["original_scale"] = sidecheck(original)
    assert result["original_scale"] == read("raw/original_scale.json")
    result["original_gate"] = (
        "PASS" if result["original_scale"]["unpaired_scale_pass"] else "FAIL"
    )
    result["protocol_note"] = (
        "See AMENDMENT.md. Original gate failed. Engineering status refers to the paired preflight fixture."
    )
    result["unpaired"] = read("raw/diagnostic.json")
    hist = np.load("raw/evolution.npz")["hist"]
    diff = np.abs(hist[:, 1:3].astype("d") - hist[:, :1])
    result["gpu_quad_repeat_mae_U_K_sigma2"] = diff.mean(
        axis=(0, 1, 2, 3, 4, 5)
    ).tolist()
    result["gpu_final_sigma"] = np.sqrt(
        hist[-1, ..., 2].astype("d").mean((0, 2, 3, 4))
    ).tolist()
    val = np.load("raw/selection.npz")["scores"]
    assert np.array_equal(val[:, :, :, :3], np.repeat(val[:, :, :, :1], 3, axis=3))
    result["native_quad_repeats_equal"] = True
    for champ, key in [(False, "pre"), (True, "champion")]:
        g = paired() if champ else gates(False)
        old = read("raw/" + key + ".json")
        for k in ["arms", "torque"]:
            assert g[k] == old[k]
        result[key] = old
    for a in "ABCD":
        assert (
            result["pre"]["arms"][a]["scale"] == result["champion"]["arms"][a]["scale"]
        )
    lib = p.compile_native("independent")
    for exam, key in [(False, "selection"), (True, "blind")]:
        old = read("raw/" + key + ".json")
        scores, rec, P, log = p.run(lib, exam, p.blindgenes() if exam else p.panel())
        for k in ("sha", "checks", "n"):
            assert log[k] == old[k], (key, k)
        assert (
            old["n"] == (960 if exam else 1024) and peak(old) < 0.2 and peak(log) < 0.2
        )
        saved = np.load("raw/" + key + ".npz")
        assert np.array_equal(saved["scores"], scores)
        observer(rec, scores)
        if not exam:
            result["winner_indices"] = validate(scores)
        else:
            assert np.array_equal(saved["probe"], P)
            confirm_blind(rec, P, scores)
            result["holm_rejections"] = ranks_check(rec, P)
        result[key] = dict(
            lives=old["n"],
            sha=old["sha"],
            p99_ms=peak(old),
            torque_checks=log["checks"],
            replay_identical=True,
        )
        print("replay", key, "p99 ms", peak(log), flush=True)
        result[key]["first_verified_replay_p99_ms"] = peak(log)
    result["raw_bytes"] = sum(
        f.stat().st_size for f in Path("raw").rglob("*") if f.is_file()
    )
    assert result["raw_bytes"] < 30_000_000
    result["paired_engineering"] = "PASS"
    result["engineering"] = result["original_gate"]
    result["protocol_note"] = (
        "AMENDMENT.md documents the matched fixture and original 2% failure. Default exit status includes the original test."
    )
    audit = Path("results/audit.json")
    if audit.exists():
        old = read(audit)
        for key in ["blind", "selection"]:
            for record in (old, result):
                assert record[key].pop("first_verified_replay_p99_ms") < 0.2
        assert old == result
    else:
        p.dump(audit, result)
    print(
        "Paired engineering PASS / original scale gate",
        result["original_gate"],
        flush=True,
    )
    if "--paired" not in sys.argv and result["original_gate"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

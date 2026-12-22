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
    init = np.load("raw/gen0.npy")
    close(pg.mean,init,0)
    for r in (0,1):
        rng=np.random.Generator(np.random.PCG64(60000+r))
        core=rng.standard_normal(60)*.35
        for i in (1,2,3): close(init[i,r,:68],init[0,r,:68],0)
        extra=np.random.default_rng(61000+r).normal(0,.35,3)
        for i in (2,3):close(init[i,r,68:71],extra,0)
        g=init[2,r]
        close(g[:56],core[np.r_[0:52,56:60]],0)
        W=(2*np.tanh(.5*g[56:60])).reshape(2,2)
        close(W.T@W,1.25**2*np.eye(2))
        close(np.linalg.det(W),1.25**2)
        mat=np.eye(2)+rng.normal(0,.6,(2,2))
        close(W[:,0],1.25*mat[:,0]/np.linalg.norm(mat[:,0]))
        close(np.tanh(.5*g[60:66]),np.clip(.30*rng.normal(size=6),-.85,.85))
        assert (g[66:68]==.5).all()
    overflow = 0
    for g, t in enumerate(log["gens"], 1):
        assert g == t["gen"] and t["L"] == 180
        for name, W, J in [("quad", 12288, 48), ("crawler", 4096, 40)]:
            w, n, e, bad, disc, leaks, limit = t[name]
            assert (
                w == W and 0 < n <= 6 * w and 0 < e <= J and not (bad or disc or leaks)
            )
            overflow += limit
        draw=pg.draw(g)
        for a,size in enumerate([68,68,71,71]):
            assert not draw[a,...,size:].any() and not init[a,...,size:].any()
        close(pg.z[:,:,:128],-pg.z[:,:,128:],0)
        for i in (1,2,3):close(pg.z[i,...,:68],pg.z[0,...,:68],0)
        close(pg.z[2,...,68:71],pg.z[3,...,68:71],0)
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
    for a,size in enumerate([68,68,71,71]):
        assert not pg.panel[a,...,size:].any()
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
        assert x.dtype == "f" and x.nbytes == [272,272,284,284][a]
        assert (
            np.array_equal(x, panel[a, i, : len(x)])
            and p.digest(x) in Path("LOCK.md").read_text()
        )
        assert np.load(f"raw/arm{p.arms[a]}.npz")["index"] == i
    return winners.tolist()


def observer(rec, scores):
    assert rec.shape[-1]==41
    assert np.all(rec[...,15:17]>=.5-1e-12)
    assert np.all(rec[...,15:17]<=rec[...,8:10]+1e-12)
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
    assert np.all((rec[...,8]>0)&(rec[...,8]<=rec[...,9]+1e-12)&(rec[...,9]<=1.000000000001))
    assert (P[...,82:94:4]>=.5-1e-12).all() and (P[...,83:94:4]>=.5).all()
    assert (P[...,84:94:4]==(P[...,77,None]>=2)*np.array([1200,3000,600])).all()
    silent=np.maximum(0,P[...,77,None]-2)*2*np.array([8,8,8,6,12])[:,None]
    assert (P[...,85:94:4]==silent*np.array([1200,3000,600])).all()
    assert (P[...,71:80]==8).all() and (P[...,81]==8).all()
    assert (P[...,94]==12*16500*np.array([8,8,8,6,12])).all()
    for i in range(8):
        est=i in (2,3,5,6,7)
        eq=i in (1,3,5,7)
        exp=5 if i>=6 else 50 if est else 0
        assert (rec[i,...,21]==exp).all()
        if not est: assert not rec[i,...,17:26].any()
        else:
            assert (rec[i,...,23:25]>0).all()
            if i>=6: assert rec[i,...,22].sum()>0
            else: assert not rec[i,...,22].any()
        if not eq: assert not rec[i,...,26:].any()
        else:
            assert rec[i,...,27].mean()>0
            for f,n in enumerate([8,8,8,6,12]): assert not rec[i,:,f,:,29+n:].any()
    # The last pre-freeze second contains 50 learning ticks. Only its
    # terminal weights, not its within-second averages, are the snapshot.
    # Native same() compares every synapse to that snapshot on every tick.
    for j in (23,24,26,27,28):
        assert (rec[5,:,:,60:,j]==rec[5,:,:,60:61,j]).all()
    for j in range(29,41):
        assert (rec[5,:,:,60:,j]==rec[5,:,:,59:60,j]).all()
    assert np.array_equal(P[..., 45], (P[..., 44] == 1) & (P[..., 42] >= 40))
    assert (P[..., 70] >= 0).all()
    cuts = np.array([2, 2, 0, 2, 4])
    assert (scores[..., 3] == cuts * 48000).all()
    assert (P[..., 46:49] == cuts[:, None] * np.array([4800, 6000, 2400])).all()
    for seg, targets in [
        (P[..., :42], np.repeat(np.eye(3), 2, 0) * np.tile([1, -1], 3)[:, None]),
        (P[..., 49:70], [[1, 0, 0], [0, 0, 0], [-1, 0, 0]]),
    ]:
        arr = seg.reshape(8, 32, 5, -1, 7)
        v = arr[..., :3]
        norm = np.linalg.norm(v, axis=-1)
        close(arr[..., 3], (v * targets).sum(-1) / np.where(norm == 0, 1, norm))
        close(arr[..., 4], np.linalg.norm(v - targets, axis=-1))
        assert np.array_equal(arr[..., 6], (arr[..., 5] > 0) & (arr[..., 4] <= 0.45))
    from diagnostics import derive as describe
    assert read("results/diagnostics.json")==describe(rec,P)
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
        "results/micro_rnn_spectrum.json"
    )
    for a, dna in zip("ABCD", p.loadgenes()):
        b = dna.astype("d")
        W = 2.0 * np.tanh(0.5 * b[56:60]).reshape(2, 2)
        alpha = 0.04 + 0.94 / (1 + np.exp(-4 * np.tanh(0.5 * b[66:68])))
        J = np.diag(1 - alpha) + np.diag(alpha) @ W
        for k, m in [("W", W), ("J", J)]:
            z = summary["eigen"][a][k]["values"]
            roots = np.array([complex(x, y) for x, y, _ in z])
            for power in range(1, 3):
                close(
                    (roots**power).sum(),
                    np.trace(np.linalg.matrix_power(m, power)),
                    1.0e-8,
                )


def ranks_check(rec, P):
    # Separately reconstruct each contrast and count sign assignments by integer support.
    R = P[..., :42].reshape(8, 32, 5, 6, 7)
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
        a, b, c, d, e, f, bm, dm = x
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
                bm-c,dm-d,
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
    assert len(ps) == len(test) == 120
    idx = np.argsort(ps)
    adjusted = np.minimum(1, np.maximum.accumulate(np.sort(ps) * np.arange(120, 0, -1)))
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
    result = {"training": history()}
    assert result["training"]["lives"] == 1228800
    assert Path("world.hpp").read_bytes() == Path("../s15r5b_top2_microcolumn/world.hpp").read_bytes()
    assert Path("gpu_engine.py").read_bytes()==Path("../s15r5b_top2_microcolumn/gpu_engine.py").read_bytes()
    p.check("units")
    for path in ["brain.hpp","warp_brain.py"]:
        src=Path(path).read_text()
        assert all(w not in src for w in (".68", "deficit", "d_int", "y[0]", "cos(", "sin("))
    assert "ctrl[i, j] = 0.68 * last[j, i]" in Path("gpu_engine.py").read_text()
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
        g = gates(champ)
        old = read("raw/" + key + ".json")
        for k in ["arms", "torque", "ticks", "fixtures"]:
            assert g[k] == old[k]
        result[key] = old
    assert result["pre"]["fixtures"]==result["champion"]["fixtures"]
    a=result["pre"]
    assert a["utc"] < read("raw/selection.json")["start"]
    from datetime import datetime
    def stamp(v):return datetime.fromisoformat(v).timestamp()
    assert Path("LOCK.initial.md").stat().st_mtime < stamp(read("raw/timing.json")["start"])
    assert stamp(read("raw/pre_diagnostic.json")["utc"]) < stamp(Path("LOCK.units.md").read_text().splitlines()[-1]) < stamp(read("raw/selection.json")["start"])
    assert Path("frozen.sha256").stat().st_mtime <= Path("champion.sha256").stat().st_mtime <= Path("raw/hex12.xml").stat().st_mtime
    assert read("raw/timing.json")["finish"] < read("raw/selection.json")["start"]
    assert read("raw/selection.json")["finish"] < Path("LOCK.md").read_text().strip().splitlines()[-1] < result["champion"]["utc"] < read("raw/blind.json")["start"]
    for mode in ["pre","champion"]:
        for name,v in result[mode]["arms"].items():
            assert v["permutations"]==48 and v["perm_error"]<1.e-12 and v["parity"]<1.e-4
            assert v["odd_trials"]==100000 and v["zero"]==v["odd"]==v["y0"]==0
            if name in "BD":
                assert v['imu_permutations']==48 and v['imu_error']<1.e-12
            assert v["inactive_max"]==v["readonly_drift"]==0
            for seq in v["active"].values(): assert len(seq)==256 and set(seq)=={8}
            if name in 'CD':
                assert v['gpu_v_injection']==v['v_injection']==0
                assert max(v['scale'].values())>.02
            if name=='A':assert v['baseline_diff']==0
            assert len(v['after_first'])==dict(A=0,B=12,C=18,D=30)[name]
            assert all(x<.02 for x in v["after_first"].values())
            assert result[mode]["ticks"]==256
            assert v["min_p_max"]>=.5 and v["min_sum_p2"]>=.5-1e-6
            assert v["silent_nonzero"]>0 and min(v["switches"].values())>0
    from sensor_audit import audit as sensor_review
    reviewed=sensor_review("champion")
    actual=rows("unit_scaling")
    assert len(reviewed)==len(actual)==60
    for x,y in zip(reviewed,actual):
        assert {k:str(v) if v is not None else "" for k,v in x.items()}==y
    result["unit_review"]=dict(n=len(reviewed),max_from_second=max(x["from_tick_2_rel_L2"] for x in reviewed),
                            max_full=max(x["full_rel_L2"] for x in reviewed))
    lib = p.compile_native("independent")
    for exam, key in [(False, "selection"), (True, "blind")]:
        old = read("raw/" + key + ".json")
        scores, rec, P, log = p.run(lib, exam, p.blindgenes() if exam else p.panel())
        for k in ("sha", "checks", "n","trajectories"):
            assert log[k] == old[k], (key, k)
        assert (
            old["n"] == (1280 if exam else 1024) and peak(old) < 0.2 and peak(log) < 0.2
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
            control_ticks=old["n"]*(21300 if exam else 16500),
            min_sum_p2=float(min(rec[...,15].min(),P[...,82:94:4].min() if exam else 1)),
            min_p_max=float(min(rec[...,16].min(),P[...,83:94:4].min() if exam else 1)),
            silent_synapse_checks=int(P[...,94].sum()+P[...,85:94:4].sum()),
            lives=old["n"],
            sha=old["sha"],
            trajectories=old["trajectories"],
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
    result["engineering"]="PASS"
    result["blind"]["clones"]=3840
    assert result["blind"]["torque_checks"]==8*32*10*(48000+4800+6000+2400)
    audit = Path("results/audit.json")
    if audit.exists():
        old = read(audit)
        for key in ["blind", "selection"]:
            for record in (old, result):
                assert record[key].pop("first_verified_replay_p99_ms") < 0.2
        assert old == result
    else:
        p.dump(audit, result)
    print("R6 PASS | 75 generations | 1024 + 1280 + 3840 native replay | 120 exact paired tests",flush=True)


if __name__ == "__main__":
    main()

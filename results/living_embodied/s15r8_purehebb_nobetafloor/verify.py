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
    assert hist.shape == (75, 4, 4, 2, 256, 2, 4) and np.isfinite(hist).all()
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
        for i in range(4):close(init[i,r,68:70],extra[:2],0)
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
        for a,size in enumerate([70]*4):
            assert not draw[a,...,size:].any() and not init[a,...,size:].any()
        close(pg.z[:,:,:128],-pg.z[:,:,128:],0)
        for i in (1,2,3):close(pg.z[i,...,:68],pg.z[0,...,:68],0)
        for i in (1,2,3):close(pg.z[i,...,68:],pg.z[0,...,68:],0)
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
                        "ATP",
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
                    part[...,3].mean(),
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
    for a,size in enumerate([70]*4):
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
                    "mean_K", "mean_ATP",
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
                scores[a,c,...,4].mean(),
                val[a, c],
                int(c == winners[a]),
            ],
        )
    for a, i in enumerate(winners):
        x = genes[a]
        assert x.dtype == "f" and x.nbytes == 288 and not x[70:].any()
        assert (
            np.array_equal(x, panel[a, i, : len(x)])
            and p.digest(x) in Path("LOCK.md").read_text()
        )
        assert np.load(f"raw/arm{p.arms[a]}.npz")["index"] == i
    return winners.tolist()


def observer(rec, scores):
    assert rec.shape[-1]==48
    assert (rec[...,41:48]>=0).all()
    assert (rec[...,47]<=.215).all()
    assert (rec[...,46]<=rec[...,43]+1.e-14).all()
    assert (rec[...,43]<=rec[...,47]+1.e-14).all()
    assert (rec[...,43]**2<=rec[...,7]+1.e-14).all()
    assert (rec[...,44:46].sum(-1)<=1).all()
    assert not rec[[0,1,4] if len(rec)==6 else [0,1],...,44].any()
    genes=p.blindgenes() if len(rec)==6 else p.panel()
    for a in ([2,3,5] if len(rec)==6 else [2,3]):
        b=2*np.tanh(0.5*genes[min(a,3),:,46].astype(float))
        beta=.18+3.9*(.5+.5*np.tanh(b))
        assert np.max(abs(rec[a,...,25]-beta[:,None,None,None]))<1e-12
    assert np.all(rec[...,15:17]>=.125-1e-12)
    close(rec[...,19],rec[...,21]+150*rec[...,22]+4*rec[...,24])
    close(rec[...,19].mean(-1),scores[...,4])
    assert np.all(rec[...,24]>=rec[...,7]-1.e-14)
    assert np.all(rec[...,24]<=rec[...,7]+.05+1.e-14)
    assert np.all(rec[...,22]>=0) and np.all(rec[...,21]>=.0001-1.e-15)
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
    assert (P[...,82:94:4]>=.125-1e-12).all() and (P[...,83:94:4]>=.125-1e-12).all()
    assert (P[...,71:80]==8).all() and (P[...,81]==8).all()
    for j in (84,85):assert not P[...,j:94:4].any()
    assert not P[...,94].any()
    for f,n in enumerate([8,8,8,6,12]): assert not rec[:,:,f,:,29+n:41].any()
    assert not rec[4:,...,60:,22].any()
    for j in (23,26,27,28):
        assert (rec[4:,:,:,60:,j]==rec[4:,:,:,60:61,j]).all()
    assert (rec[4:,:,:,60:,29:41]==rec[4:,:,:,59:60,29:41]).all()
    assert np.array_equal(P[..., 45], (P[..., 44] == 1) & (P[..., 42] >= 40))
    close(P[...,42],P[...,95:97].mean(-1),1e-9)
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
    X.extend([rec[...,j].mean(-1).mean(-1) for j in (8,)])
    test = rows("paired_holm")
    ps = []
    assert metrics=="hit6 cos6 spin_cos hold_err waypoint_pass waypoint_mm_s Hex12_pass upright K_obs_270 wake_ratio sum_p2".split()
    assert contrasts=="PureHebb NoBetaFloor Interaction B-A C-A D-A D-B D-C A-A_NoPlastic D-D_NoPlastic".split()
    for metric, x, den in zip(metrics, X, [30, 1, 1, 1, 5, 1, 1, 1650, 1, 1, 1]):
        a, b, c, d, e, f = x
        for name, y in zip(
            contrasts,
            [
                (b + d - (a + c)) * 0.5,
                (c + d - (a + b)) * 0.5,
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
            assert len(values)==int(row["nonzero"]) and int(row["n"])==32
            close(float(row["median_delta"]),np.median(y)/den)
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
    assert len(ps) == len(test) == 110
    idx = np.argsort(ps)
    adjusted = np.minimum(1, np.maximum.accumulate(np.sort(ps) * np.arange(110, 0, -1)))
    for i, v in zip(idx, adjusted):
        assert float(test[i]["p_holm"]) == v and int(test[i]["reject"]) == (v <= 0.05)
    return int((adjusted <= 0.05).sum())


def verify_units(g):
    tab=rows("unit_scaling")
    assert len(tab)==120
    for row in tab:
        v=g['arms'][row['arm']]
        key='_'.join([row['n'],row['group'],row['factor']])
        for k in ['first_tick_scale','first_tick_relative','scale','after_first']:
            assert row[k]==('' if v[k][key] is None else str(v[k][key]))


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
    assert Path("world.hpp").read_bytes() == Path("../s15r7_runtime_atp_softroute/world.hpp").read_bytes()
    assert Path("gpu_engine.py").read_bytes()==Path("../s15r7_runtime_atp_softroute/gpu_engine.py").read_bytes()

    raw_ref=Path("../s15r7_runtime_atp_softroute/brain.hpp").read_text().replace("namespace infant","namespace r7")
    assert Path("reference.hpp").read_text()==raw_ref
    assert Path("reference_fixed.hpp").read_text()==raw_ref.replace("namespace r7","namespace r7fixed").replace(".18 + 1.64 * gate(b[46] - .45)", ".18 + 3.9 * gate(b[46])").replace("beta[k] += g.sharpen * p * (target - beta[k]);","").replace(".012 + .203 * ch(38)", ".215 * ch(38)")
    for path in ["brain.hpp","warp_brain.py"]:
        src=Path(path).read_text()
        assert all(w not in src for w in (".68", "deficit", "d_int", "y[0]", "cos(", "sin(", "err_pred","err_base","b_pred","g.damp"))
    assert "ctrl[i, j] = 0.68 * last[j, i]" in Path("gpu_engine.py").read_text()
    hist = np.load("raw/evolution.npz")["hist"]
    diff = np.abs(hist[:, 1:3].astype("d") - hist[:, :1])
    result["gpu_quad_repeat_mae_U_K_sigma2_atp"] = diff.mean(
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
    assert Path("frozen.sha256").stat().st_mtime <= Path("champion.sha256").stat().st_mtime <= Path("raw/hex12.xml").stat().st_mtime
    assert read("raw/timing.json")["finish"] < read("raw/selection.json")["start"]
    assert read("raw/selection.json")["finish"] < Path("LOCK.md").read_text().strip().splitlines()[-1] < result["champion"]["utc"] < read("raw/blind.json")["start"]
    for mode in ["pre","champion"]:
        for name,v in result[mode]["arms"].items():
            assert v["permutations"]==48 and v["perm_error"]<1.e-12 and v["parity"]<1.e-4
            assert v["odd_trials"]==100000 and v["zero"]==v["odd"]==v["y0"]==0
            assert v['imu_permutations']==48 and v['imu_error']<1.e-12
            assert v['atp_parity']<1.e-5 and v['max_mass_error']<1.e-6
            assert v['gpu_v_injection']==v['v_injection']==0
            assert len(v['after_first'])==30 and max(v['after_first'].values())<.02
            assert v["inactive_max"]==v["readonly_drift"]==0
            assert result[mode]["ticks"]==256
            assert v['min_prob']>0 and v['reference_max']==0 and v["zero_stream_max"]==0
            assert v['gpu_softmax_error']<1.e-5 and v['gpu_account_error']<1.e-5
            assert set(v["parity_by_width"])=={"6","8","12"}
            if name=="A":assert v["original_r7_max"]==0
    verify_units(result["champion"])
    lib = p.compile_native("independent")
    for exam, key in [(False, "selection"), (True, "blind")]:
        old = read("raw/" + key + ".json")
        scores, rec, P, log = p.run(lib, exam, p.blindgenes() if exam else p.panel())
        for k in ("sha", "checks", "n","trajectories"):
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
    result["blind"]["clones"]=2880
    assert result["blind"]["torque_checks"]==6*32*10*(48000+4800+6000+2400)
    audit = Path("results/audit.json")
    if audit.exists():
        old = read(audit)
        for key in ["blind", "selection"]:
            for record in (old, result):
                assert record[key].pop("first_verified_replay_p99_ms") < 0.2
        assert old == result
    else:
        p.dump(audit, result)
    print("R8 PASS | 75 generations | 1024 + 960 + 2880 native replay | 110 exact paired tests",flush=True)


if __name__ == "__main__":
    main()

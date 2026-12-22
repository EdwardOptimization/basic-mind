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
    # Separate optimizer replay, independent of PGPE.update, ranks, and draw().
    streams=[]
    for r in [0,1]:
        rng=np.random.default_rng(60000+r)
        rng.standard_normal(60+4+6+1)
        ext=np.random.default_rng(61000+r)
        ext.standard_normal(3)
        streams.append((rng,ext))
    mu=init.copy()
    m=np.zeros_like(mu)
    v=np.zeros_like(mu)
    winners=np.full((4,2),-np.inf)
    panel=np.zeros_like(pg.panel)
    origin=np.zeros_like(pg.origin)
    means=z["means"]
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
        assert t["torque_checks"]==([65536,32768] if g in [1,75] else [])
        assert np.min(h[...,3])>=.70
        fit=h[...,1].copy()
        fit[:,1::2]/=h[:,1::2,...,3]
        score=2*(h[...,0]+fit).mean((0,4))
        for r,(rng,ext) in enumerate(streams):
            noise=np.zeros((256,72))
            u=rng.standard_normal((128,73))
            noise[:128,:52]=u[:,:52]
            noise[:128,52:68]=u[:,56:72]
            noise[:128,68:70]=ext.standard_normal((128,3))[:,:2]
            noise[128:]=-noise[:128]
            close(noise,pg.z[0,r],0)
            for a in range(4):
                y=score[a,r]
                proposal=(mu[a,r]+(.35-.25*(g-1)/74)*noise).astype('f')
                close(proposal,draw[a,r],0)
                i=y.argmax()
                if g>=46 and y[i]>winners[a,r]:
                    winners[a,r]=y[i]
                    panel[a,r,3]=proposal[i]
                    origin[a,r]=g,i
                # Midrank from pairwise comparisons, including ties.
                mid=((y[:,None]>y).sum(1)+(y[:,None]>=y).sum(1)-1)*.5
                grad=(mid/255-.5)@noise/256
                m[a,r]=.9*m[a,r]+.1*grad
                v[a,r]=.999*v[a,r]+.001*grad**2
        mu+=.08*m/(1-.9**g)/(np.sqrt(v/(1-.999**g))+1.e-8)
        close(mu,means[g-1],0)
        if g in (55,65,75):
            panel[:,:,{55:0,65:1,75:2}[g]]=mu
        pg.update(g, score)
        close(pg.mean, means[g - 1], 0)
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
                        "ATP","ATP_active","K_per_ATP",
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
                    part[...,3].mean(), (part[...,3]-.7).mean(), (part[...,1]/part[...,3]).mean(),
                    np.sqrt(part[..., 2].mean()),
                    np.sqrt(part[:, y.argmax(), :, 2].mean()),
                    y.argmax(),
                    t["seconds"],
                    t["Msteps_s"],
                    180,
                ],
            )
    close(origin,z['origin'],0)
    close(panel,z['candidates'],0)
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
    k=scores[...,1].copy()
    k[1::2]/=scores[1::2,...,4]
    val=2*(scores[...,0]+k).mean((-2,-1))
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
    assert rec.shape[-1]==53
    assert (rec[...,41:48]>=0).all()
    assert (rec[...,47]<=.215).all()
    assert (rec[...,46]<=rec[...,43]+1.e-14).all()
    assert (rec[...,43]<=rec[...,47]+1.e-14).all()
    assert (rec[...,43]**2<=rec[...,7]+1.e-14).all()
    assert (rec[...,44:46].sum(-1)<=1).all()
    assert (rec[...,19]>=.70).all()
    close(rec[...,24],rec[...,7]+.05*rec[...,52])
    assert (rec[...,49]<=rec[...,20]).all() and (rec[...,51]<=rec[...,50]).all()
    assert not rec[:6 if len(rec)==12 else 2,...,49].any()
    assert not rec[:6 if len(rec)==12 else 2,...,51].any()
    genes=p.blindgenes() if len(rec)==12 else p.panel()
    for a,i in enumerate([0,1,2,3,0,1,0,1,2,3,2,3] if len(rec)==12 else range(4)):
        b=2*np.tanh(0.5*genes[i,:,46].astype(float))
        beta=.18+3.9*(.5+.5*np.tanh(b))
        assert np.max(abs(rec[a,...,25]-beta[:,None,None,None]))<1e-12
    assert np.all(rec[...,15:17]>=.125-1e-12)
    close(rec[...,19],.7+rec[...,21]+40*rec[...,22]+12*rec[...,24])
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
    for i, j in [(0, 4),(1,5),(8,10),(9,11)]:
        assert np.array_equal(rec[i, :, :, :60], rec[j, :, :, :60])
    assert np.array_equal(P[..., 0:7], P[..., 49:56])
    assert np.all((rec[...,8]>0)&(rec[...,8]<=rec[...,9]+1e-12)&(rec[...,9]<=1.000000000001))
    assert (P[...,82:94:4]>=.125-1e-12).all() and (P[...,83:94:4]>=.125-1e-12).all()
    assert (P[...,71:80]==8).all() and (P[...,81]==8).all()
    for j in (84,85):assert not P[...,j:94:4].any()
    assert not P[...,94].any()
    for f,n in enumerate([8,8,8,6,12]): assert not rec[:,:,f,:,29+n:41].any()
    assert not rec[[4,5,10,11],...,60:,22].any()
    for j in (23,26,27,28):
        assert (rec[[4,5,10,11],:,:,60:,j]==rec[[4,5,10,11],:,:,60:61,j]).all()
    assert (rec[[4,5,10,11],:,:,60:,29:41]==rec[[4,5,10,11],:,:,59:60,29:41]).all()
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
        arr = seg.reshape(12, 32, 5, -1, 7)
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
    R = P[..., :42].reshape(12, 32, 5, 6, 7)
    X=[P[...,45].sum(-1),P[...,42].mean(-1),P[:,:,4,45],R[...,3].mean(-1).mean(-1),
       (rec[...,19].mean(-1)-.70).mean(-1),rec[...,8].mean(-1).mean(-1),
       rec[...,7].mean(-1).mean(-1),rec[...,220:300,22].mean(-1).mean(-1)]
    X=X+X[:3]+[(rec[...,49].mean(-1)/rec[...,20].mean(-1)).mean(-1)]
    test=rows("paired_holm")
    ps=[]
    assert metrics=="waypoint_pass_50Hz waypoint_mm_s_50Hz Hex12_pass_50Hz cos6_50Hz ATP_active_50Hz sum_p2_50Hz sigma2_50Hz remodel_late_50Hz waypoint_pass_5Hz waypoint_mm_s_5Hz Hex12_pass_5Hz blind_td_share_5Hz".split()
    assert contrasts=="BasalATP SparseTrain Interaction B-A D-C C-A D-B D-A A-A_NoPlastic B-B_NoPlastic C_5Hz-C_5Hz_NoPlastic D_5Hz-D_5Hz_NoPlastic".split()
    for j,(metric,x) in enumerate(zip(metrics,X)):
        den=5 if j in [0,8] else 1
        a,b,c,d,e,f=x[:6] if j<8 else x[6:]
        tail=[a-e,b-f,None,None] if j<8 else [None,None,c-e,d-f]
        for name,y in zip(contrasts,[(b+d-(a+c))*.5,(c+d-(a+b))*.5,((d-c)-(b-a))*.5,
                                      b-a,d-c,c-a,d-b,d-a]+tail):
            row = test[len(ps)]
            assert row["metric"] == metric and row["contrast"] == name
            if y is None:
                assert not row['p_exact'] and not row['p_holm'] and float(row['holm_input'])==1 and row['n']=='0'
                ps.append(1.)
                continue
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
    assert len(ps) == len(test) == 144
    idx = np.argsort(ps)
    adjusted = np.minimum(1, np.maximum.accumulate(np.sort(ps) * np.arange(144, 0, -1)))
    for i, v in zip(idx, adjusted):
        if not test[i]["p_exact"]:continue
        assert float(test[i]["p_holm"]) == v and int(test[i]["reject"]) == (v <= 0.05)
    return int((adjusted <= 0.05).sum())


def main():
    if Path("checksums.sha256").exists():p.check("checksums")
    if Path("champion.failed.sha256").exists():
        from stopped import stopped
        stopped(sys.modules[__name__])
    p.check("sources","initial","training","native","frozen","champion","stage2","measured")
    src=Path("../s15r8_purehebb_nobetafloor")
    for name in ["world.hpp","streams.py","atlas.py","warm.py","raw/quad.xml","raw/crawler.xml","raw/hex12.xml"]:
        assert Path(name).read_bytes()==(src/name).read_bytes()
    assert Path("reference.hpp").read_bytes()==(src/"brain.hpp").read_bytes()
    assert Path("train.py").read_text().split("def sentinel")[0]==(src/"train.py").read_text().split("def main()")[0]
    assert p.arms==["A","B","C","D","A-NoPlastic","B-NoPlastic","A-5Hz","B-5Hz","C-5Hz","D-5Hz","C-5Hz-NoPlastic","D-5Hz-NoPlastic"]
    result={"training":history()}
    assert result["training"]["lives"]==1228800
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
        assert g["passed"] and not g["failures"]
        for k in ["arms", "ticks", "passed", "champions"]:
            assert g[k] == old[k]
        result[key] = old
    expected=[]
    for stage in ['pre','champion']:
        for a,v in result[stage]['arms'].items():
            assert v['blind_ticks']==690
            assert len(v['scaling'])==30 and len(v['parity'])==6
            for z in v['scaling']:
                expected.append([stage,a,*[str(x) if x is not None else "" for x in z.values()]])
    assert [list(x.values()) for x in rows("unit_scaling")]==expected
    a=result["pre"]
    assert a["utc"] < read("raw/selection.json")["start"]
    from datetime import datetime
    def stamp(v):return datetime.fromisoformat(v).timestamp()
    assert Path("LOCK.initial.md").stat().st_mtime < stamp(read("raw/timing.json")["start"])
    assert Path("frozen.sha256").stat().st_mtime <= Path("champion.sha256").stat().st_mtime <= Path("raw/hex12.xml").stat().st_mtime
    assert read("raw/timing.json")["finish"] < read("raw/selection.json")["start"]
    assert read("raw/selection.json")["finish"] < Path("LOCK.md").read_text().strip().splitlines()[-1] < result["champion"]["utc"] < read("raw/blind.json")["start"]
    assert a['utc']<read('raw/timing.json')['start']
    lib = p.compile_native("independent")
    for exam, key in [(False, "selection"), (True, "blind")]:
        old = read("raw/" + key + ".json")
        scores, rec, P, log = p.run(lib, exam, p.blindgenes() if exam else p.panel())
        for k in ("sha", "checks", "n","trajectories"):
            assert log[k] == old[k], (key, k)
        assert (
            old["n"] == (1920 if exam else 1024) and peak(old) < 0.2 and peak(log) < 0.2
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
    result['statistics']=dict(family=144,exact=120,unavailable=24)
    result['training']['gpu_sentinel_checks']=196608
    result["blind"]["clones"]=5760
    assert result["blind"]["torque_checks"]==12*32*10*(48000+4800+6000+2400)
    audit = Path("results/audit.json")
    if audit.exists():
        old = read(audit)
        for key in ["blind", "selection"]:
            for record in (old, result):
                assert record[key].pop("first_verified_replay_p99_ms") < 0.2
        assert old == result
    else:
        p.dump(audit, result)
    print("R9 engineering PASS | 75 generations | 1024 + 1920 + 5760 native replay | 120 exact paired tests, 24 missing controls, Holm family 144",flush=True)


if __name__ == "__main__":
    main()

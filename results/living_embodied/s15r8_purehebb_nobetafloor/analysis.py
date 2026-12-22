"""Deterministic tables from FP64 records. No training or selection."""

import runtime
from pathlib import Path
import csv, json
import numpy as np
from pipeline import arms, fields, directions, dump, loadgenes, check

contrasts = [
    "PureHebb",
    "NoBetaFloor",
    "Interaction",
    "B-A",
    "C-A",
    "D-A",
    "D-B",
    "D-C",
    "A-A_NoPlastic",
    "D-D_NoPlastic",

]
metrics = [
    "hit6",
    "cos6",
    "spin_cos",
    "hold_err",
    "waypoint_pass",
    "waypoint_mm_s",
    "Hex12_pass",
    "upright",
    "K_obs_270",
    "wake_ratio","sum_p2",
]
units = {"hit6": 30, "waypoint_pass": 5, "Hex12_pass": 1, "upright": 1650}
body = ["Quad8"] * 3 + ["Crawler6", "Hex12"]
masks = [10, 160, 0, 40, 170]
widths = [8, 8, 8, 6, 12]


def differences(x, m):
    den = units.get(m, 1)
    if m in units:
        x = np.rint(x * den).astype("i")
    a, b, c, d, ap, dp = x
    return (
        np.array(
            [
                ((b + d) - (a + c)) / 2,
                ((c + d) - (a + b)) / 2,
                (d - c) - (b - a),
                b - a,
                c - a,
                d - a,
                d - b,
                d - c,
                a - ap,
                d - dp,

            ]
        )
        / den
    )


def exact(d):
    d = d[d != 0]
    x = np.abs(d)
    ranks = 1 + (x[:, None] < x).sum(0) + (x[:, None] <= x).sum(0)
    # rank doubled = 1 + #strictly smaller + #no larger
    w = int(ranks[d > 0].sum())
    v = int(ranks.sum()) - w
    freq = np.array([1], dtype=np.int64)
    for r in ranks:
        freq = np.pad(freq, (0, r)) + np.pad(freq, (r, 0))
    return (
        len(d),
        w / 2,
        v / 2,
        min(1.0, float(2 * freq[: min(v, w) + 1].sum() / 2 ** len(d))),
    )


def holm(seed):
    rows = []
    for m in metrics:
        for k, d in zip(contrasts, differences(seed[m], m)):
            n, w, v, p = exact(d)
            rows.append(
                dict(
                    metric=m,
                    contrast=k,
                    n=32,
                    nonzero=n,
                    mean_delta=d.mean(),
                    median_delta=np.median(d),
                    Wplus=w,
                    Wminus=v,
                    p_exact=p,
                )
            )
    adj = 0.0
    for i, r in enumerate(sorted(rows, key=lambda r: r["p_exact"])):
        adj = min(1.0, max(adj, (len(rows) - i) * r["p_exact"]))
        r.update(p_holm=adj, reject=int(adj <= 0.05))
    return rows


from dynamics import spectrum


def derive(rec, P):
    R = P[..., :42].reshape(6, 32, 5, 6, 7)
    S = P[..., 49:70].reshape(6, 32, 5, 3, 7)

    def energy(lo, hi):
        return rec[..., lo:hi, 7].mean(-1)

    vals = dict(
        hit6=R[..., 6].mean(-1),
        cos6=R[..., 3].mean(-1),
        spin_cos=R[..., 4:, 3].mean(-1),
        hold_err=P[..., 70],
        waypoint_pass=P[..., 45],
        waypoint_mm_s=P[..., 42],
        waypoint_injured_mm_s=P[...,95],
        waypoint_repaired_mm_s=P[...,96],
        upright=rec[..., 3].mean(-1),
        K_obs_270=rec[..., 269, 4] * rec[..., 269, 5],
        atp_total=rec[...,19].mean(-1),
        sum_p2=rec[...,8].mean(-1),
        atp_col=rec[...,21].mean(-1),
        atp_remodel=rec[...,22].mean(-1),
        atp_dither=rec[...,24].mean(-1),
        beta_mean=rec[...,25].mean(-1),
        E_t=rec[...,17].mean(-1),
        abs_post_fluct=rec[...,41].mean(-1),
        abs_xi=rec[...,42].mean(-1),
        sigma_mean=rec[...,43].mean(-1),
        under_012=rec[...,44].mean(-1),
        over_203=rec[...,45].mean(-1),
        sigma2=rec[...,7].mean(-1),
        action2=20*(rec[...,24]-rec[...,7]).mean(-1),
        storm=rec[..., 20:40, 3].min(-1),
        pre=energy(50, 60),
        wake=energy(60, 70),
        injured=energy(290, 300),
        repaired=energy(300, 330),
        captures=P[..., 43],
        waypoint_up=P[..., 44],
        forward_cos=S[..., 0, 3],
        backward_cos=S[..., 2, 3],
        switch_hit=S[..., 0, 6] * S[..., 2, 6],
        hold_up=S[..., 1, 5],
    )
    seed = {k: v.mean(-1) for k, v in vals.items()}
    seed.update(
        Hex12_pass=P[:, :, 4, 45],
        Hex12_mm_s=P[:, :, 4, 42],
        Hex12_captures=P[:, :, 4, 43],
        wake_ratio=seed["wake"] / seed["pre"],
        repair_ratio=seed["repaired"] / seed["injured"],
    )
    assert all(np.isfinite(x).all() for x in seed.values())
    return vals, seed, R, S


def tables(rec, P):
    vals, seed, R, S = derive(rec, P)
    rows = {
        k: []
        for k in [
            "blind_coverage",
            "blind_ondemand",
            "blind_zeroshot_waypoint",
            "blind_stop_hold",
            "w_dq_xray","phase_diagnostics",
        ]
    }
    for i in np.ndindex(6, 32, 5):
        a, s, f = i
        h = dict(arm=arms[a], seed=8101 + s, arena=fields[f])
        p = P[i]
        v = {k: x[i] for k, x in vals.items()}
        rows["blind_coverage"].append(
            dict(
                **h,
                **v,
                rho270=rec[i][269, 4],
                V270=rec[i][269, 5],
                wake_ratio=v["wake"] / v["pre"],
                repair_ratio=v["repaired"] / v["injured"],
            )
        )
        rows["blind_zeroshot_waypoint"].append(
            dict(**h, mm_s=p[42],injured_mm_s=p[95],repaired_mm_s=p[96], captures=int(p[43]), up=int(p[44]), passed=int(p[45]))
        )
        for name, t in zip(directions, R[i]):
            rows["blind_ondemand"].append(
                dict(
                    **h,
                    direction=name,
                    x=t[0],
                    y=t[1],
                    spin=t[2],
                    cos=t[3],
                    err=t[4],
                    up=int(t[5]),
                    hit=int(t[6]),
                )
            )
        transition = dict(**h, hold_mm_s=p[70], switch_hit=int(v["switch_hit"]))
        for phase, t in zip(["forward", "hold", "backward"], S[i]):
            for key, x in zip(["x", "y", "spin", "cos", "err", "up", "hit"], t):
                if key != "cos" or phase != "hold":
                    transition[phase + "_" + key] = x
        rows["blind_stop_hold"].append(transition)
        for phase,lo,hi in (("birth",0,20),("storm",20,40),("pre",50,60),
            ("wake",60,70),("adapt",70,300),("repair",300,330)):
            part=rec[i][lo:hi]
            win=dict(**h,phase=phase,start_s=lo,end_s=hi)
            ticks=len(part)*50
            row=dict(**win,ticks=ticks,ATP_total=part[:,19].mean(),atp_col=part[:,21].mean(),
                     atp_remodel=part[:,22].mean(),atp_dither=part[:,24].mean(),
                     sum_p2=part[:,8].mean(),p_max=part[:,9].mean(),beta_mean=part[:,25].mean(),
                     E_t=part[:,17].mean(),sigma2=part[:,7].mean(),
                     action2=20*(part[:,24]-part[:,7]).mean(),
                     V_t=part[:,18].mean(),mean_abs_delta=part[:,20].mean(),norm_wV=part[:,23].mean())
            row.update(abs_post_fluct=part[:,41].mean(),abs_xi=part[:,42].mean(),
                       abs_delta_w=part[:,22].mean(),sigma_mean=part[:,43].mean(),
                       sigma_rms=np.sqrt(row["sigma2"]),sigma_min=part[:,46].min(),sigma_max=part[:,47].max(),
                       under_012=part[:,44].mean(),over_203=part[:,45].mean(),
                       upright=part[:,3].mean(),cmd_error=np.linalg.norm(part[:,:3]-part[:,11:14],axis=1).mean(),
                       K_obs=(part[:,4]*part[:,5]).mean(),
                       min_sum_p2=part[:,15].min(),min_p_max=part[:,16].min())
            rows["phase_diagnostics"].append(row)
            for j,w in enumerate(part[-1,29:29+widths[f]]):
                rows["w_dq_xray"].append(dict(**win,joint=j,
                    cut=int(60<=lo<300 and ((masks[f]>>j)&1)),w_dq_end=w,
                    all_joint_mean=part[:,26].mean(),all_joint_mean_abs=part[:,27].mean(),
                    all_joint_rms=np.sqrt(part[:,28].mean())))
        for u,phase,seconds in [(0,"recall",24),(1,"waypoint",60),(2,"transition",12)]:
            lo=82+4*u
            rows.setdefault("probe_routing",[]).append(dict(**h,phase=phase,ticks=seconds*50,
              min_sum_p2=p[lo],min_p_max=p[lo+1],dual_ticks=int(p[lo+2]),silent_synapses=int(p[lo+3])))
    rows["paired_holm"] = holm(seed)
    rows["paired_seeds"] = [dict(arm=a, seed=8101+j, **{k:seed[k][i,j] for k in metrics})
                             for i,a in enumerate(arms) for j in range(32)]
    summary = {}
    for i, a in enumerate(arms):
        s = summary[a] = {k: float(x[i].mean()) for k, x in seed.items()}
        s.update(
            direction_cos=R[i, ..., 3].mean((0, 1)).tolist(),
            direction_hit=R[i, ..., 6].mean((0, 1)).tolist(),
            arenas={
                f: {k: float(x[i, :, j].mean()) for k, x in vals.items()}
                for j, f in enumerate(fields)
            },
        )
        s.update(sum_p2=rec[i,...,8].mean(),p_max=rec[i,...,9].mean(),
                 min_sum_p2=min(rec[i,...,15].min(),P[i,...,82:94:4].min()),
                 min_p_max=min(rec[i,...,16].min(),P[i,...,83:94:4].min()))
        g=loadgenes()[[0,1,2,3,0,3][i]].astype(float)
        hv=2*np.tanh(.5*g[68:70])
        s['estimator']=dict(lr_V=.002+.148*(.5+.5*np.tanh(hv[0])),
                gamma_V=.96*(.5+.5*np.tanh(hv[1])))
        s["payload"]=dict(width=72,structural_bytes=(280 if i in (0,1,4) else 268),direct_bytes=(264 if i in (0,1,4) else 252))
        s["action_noise_proxy"]=s["action2"]/s["sigma2"]
        s["phases"]={}
        for phase in ["birth","storm","pre","wake","adapt","repair"]:
            part=[v for v in rows["phase_diagnostics"] if v["arm"]==a and v["phase"]==phase]
            s["phases"][phase]={k:np.mean([v[k] for v in part]) for k in list(part[0])[7:]}
            ph=s["phases"][phase]
            ph["sigma_rms"]=np.sqrt(ph["sigma2"])
            for key,fn in [("sigma_min",min),("sigma_max",max)]: ph[key]=fn(v[key] for v in part)
        s['late_remodel']=rec[i,...,270:300,22].mean()
        s['steady_wdq_abs']=rec[i,...,70:300,27].mean()
        s['steady_wdq_mean']=rec[i,...,70:300,26].mean()
    assert len(rows['paired_holm'])==110
    return rows, dict(
        arms=summary,
        eigen=spectrum(),
        holm=dict(
            family=110,
            alpha=0.05,
            rejections=sum(r["reject"] for r in rows["paired_holm"]),
            n=32,
        ),
        directions=directions,
    )


def main():
    check("frozen", "native", "stage2", "champion")
    from pipeline import compile_native, run, blindgenes, digest
    import json
    expected = json.loads(Path("raw/blind.json").read_text())["sha"]
    if Path("tmp/records.npy").exists():
        rec = np.load("tmp/records.npy")
    else:
        _,rec,_,log = run(compile_native("tables"),True,blindgenes())
        assert log["sha"] == expected
    probe = np.load("raw/blind.npz")["probe"]
    assert [digest(rec),digest(probe)] == expected[1:]
    rows,s = tables(rec,probe)
    for k, data in rows.items():
        with open("results/" + k + ".csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    with open("results/unit_scaling.csv","w") as f:
        w=csv.writer(f)
        keys=["first_tick_scale","first_tick_relative","scale","after_first"]
        w.writerow(["arm","n","group","factor",*keys])
        for arm,v in json.loads(Path("raw/champion.json").read_text())["arms"].items():
            for key in v["scale"]:
                w.writerow([arm,*key.split("_"),*[v[k][key] for k in keys]])
    dump("results/summary.json", s)
    dump("results/micro_rnn_spectrum.json", s["eigen"])


if __name__ == "__main__":
    main()

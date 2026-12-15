"""Independent reconstruction of the pre-registered families and per-world accounting.

No environment creation. Only the state of the archived controllers is instantiated.
Every CSV and JSON generated here can be reconstructed by running this module without --write.
"""
from __future__ import annotations
import argparse
from collections import Counter
from fractions import Fraction
import csv
import io
import json
import math
from pathlib import Path
import itertools
import hashlib
import ast
import inspect
import textwrap
import numpy as np
import torch

from ..collect import FULL, VLA, FLAT, UNC, RESULTS as R, sha, CACHE
from ..audit_results import (BASE, OUT, REPLAY, D1, D1_RESULTS, D2, D2_RESULTS, D3, D3_RESULTS, OLD,
                              PANELS, PRIOR, OPEN, read, canonical, audit, timing_report)
from ..checkpoint import MODEL, TRUNK, safe, materialize
from ..genome import ZERO, decode

A, B, C = PANELS
LABELS = ("Static", "Flat", "PriorOnly", "OpenLoop", "Unconstrained", "Full")
ARMS = (VLA, FLAT, PRIOR, OPEN, UNC, FULL)
VERSIONS = (("7C-bis", BASE/"v4_7cbis_benchmark_results.json", OLD),
            ("7D-1", D1_RESULTS, D1), ("7D-2", D2_RESULTS, D2), ("7D-3", D3_RESULTS, D3), ("7D-4", OUT, FULL))
CONTROL = "untrained_meta_init"
W = R / "witness_contacts.json"
SHORT = dict(zip(PANELS, "ABC"))


def shapes(rows):
    keys = {}
    for rec in rows:
        key = rec["seed"], rec["world"]
        assert key not in keys
        keys[key] = rec
    return keys


def stage_tables(run, data):
    comparisons, worlds, birth, freeze = [], {}, [], []
    paired = {}
    for version, path, agent in VERSIONS:
        item = run if agent == FULL else read(path)
        day = item["day1_single_factor_same_recipient_audit"]
        for label in ("ungrown", "conserved_zero_residual", "bridge_only_unconstrained", "full_unconstrained"):
            row = day[label + "_infant"]
            mx = day["growth_metadata"][label]
            birth.append(dict(version=version, branch=label, n=row["n_trials"],
                        wins=row["successes"], breaks=row["damaged"], du=mx.get("max_action_shock_du"),
                        core_unchanged=mx.get("infant_params_bit_exact")))
        for name, r in item["p4b_dual_sensory_freeze"].items():
            freeze.append(dict(version=version, case=name, n=r["n_trials"], wins=r["successes"], breaks=r["damaged"]))
        assert set(item["overall_scoreboard"]) == {*ARMS[:-1], agent}
        for name, label in zip((*ARMS[:-1], agent), LABELS, strict=True):
            a, b, c = [list(shapes(item[q][name]["records"]).values()) for q in PANELS]
            d = dict(version=version, arm=label)
            for records, stage, pref in ((a, "A", ""), (b, "B", ""), (c, "C1", "att1_"), (c, "C2", "att2_")):
                for k in ("success", "damaged"):
                    d[f"{stage}_{k}"] = sum(int(r[pref+k]) for r in records)
            for body, tag in (("drawer_c", "drawer"), ("peg_c", "peg")):
                sub = [v for v in c if v["body_mode"] == body]
                assert len(sub) == 20
                for k in ("att1_success", "att1_damaged", "att2_success", "att2_damaged",
                          "persistence_successes", "persistence_trials"):
                    d[tag + "_" + k] = sum(int(r[k]) for r in sub)
            d.update(**{t:sum(int(row[t]) for row in c) for t in ("persistence_trials", "persistence_successes")})
            board = item["overall_scoreboard"][name]
            d["total"] = sum(d[k+"_success"] for k in ("A","B","C2"))
            d["damage"] = sum(d[k+"_damaged"] for k in ("A","B","C2"))
            d["collateral"] = sum(int(r["att2_collat"]) for r in c) + sum(int(r["collateral_fragile_broken"]) for r in a+b)
            assert d["total"] == board["total_successes"] and d["damage"] == board["total_damaged"]
            assert d["collateral"] == board["total_collateral_fragile_broken"]
            comparisons.append(d)
            for q, records in zip(PANELS, (a,b,c)):
                for (seed, world), row in shapes(records).items():
                    key = (SHORT[q], seed, world)
                    field = version+"_"+label
                    w = worlds.setdefault(key, dict(panel=key[0], seed=seed, world=world,
                                          mechanism=row.get("body_mode", key[0])))
                    for k in ("success", "damaged"):
                        w[field+"_"+k] = int(row[("att2_" if q == C else "")+k])
            if name == agent:
                paired[version] = {q: item[q][agent]["records"] for q in PANELS}
    assert len(worlds) == 100 and len(comparisons) == 30 and len(birth) == 20 and len(freeze) == 30
    assert all(len(r) == 64 for r in worlds.values())
    data["phase_comparisons.csv"] = comparisons
    data["paired_worlds.csv"] = list(worlds.values())
    data["day_one.csv"], data["p4b.csv"] = birth, freeze
    return paired


def exact(delta):
    """Independent binomial tail via lower-tail complement. No normal approximation."""
    wins, losses = delta.count(1), delta.count(-1)
    assert wins + losses + delta.count(0) == len(delta)
    n = wins + losses
    numer = (1 << n) - sum(math.comb(n, j) for j in range(wins))
    return float(Fraction(numer, 1 << n))


def signs(values):
    v = [a for _, a in values]
    groups = Counter()
    for seed, d in values:
        groups[seed] += d
    assert set(groups) == set(range(8100,8105))
    by = [groups[i] for i in sorted(groups)]
    flips = [sum(s if (mask >> j) & 1 else -s for j,s in enumerate(by)) for mask in range(32)]
    return dict(n=len(v), wins=v.count(1), losses=v.count(-1), ties=v.count(0), delta=sum(v),
                by_seed=by, exact_p_greater=exact(v), seed_signflip_p=sum(t>=sum(v) for t in flips)/32)


def adjust(values):
    result = {name:signs(pairs) for name,pairs in values.items()}
    for a, b in (("exact_p_greater","holm_p"),("seed_signflip_p","seed_holm_p")):
        for x in result.values():
            candidates = [t[a] for t in result.values() if t[a] <= x[a]]
            x[b] = min(1., max(p * sum(v[a] >= p for v in result.values()) for p in candidates))
    return result


def delta(left, right, col="success", a="", b=""):
    u, v = shapes(left), shapes(right)
    assert u.keys() == v.keys()
    return [(k[0],int(u[k][a+col]) - int(v[k][b+col])) for k in sorted(u)]


def contrast(run, stages, audited, data):
    z = stages["7D-4"]
    aux = run["mechanism_controls"]
    interventions = {k:v["records"] for k,v in aux["results"].items()}
    g0 = {A:interventions[CONTROL+"_a"],B:interventions[CONTROL+"_b"],
          C:aux[CONTROL+"_c"]["records"]}
    pri = run[C][PRIOR]["records"]
    def diff(target, metric="success"):
        result = []
        for panel in PANELS:
            s = "att2_" if panel == C else ""
            result.extend(delta(z[panel],target[panel],metric,s,s))
        return result
    vs = dict(all_vs_7d3=diff(stages["7D-3"]),all_vs_7d2=diff(stages["7D-2"]),all_vs_7d1=diff(stages["7D-1"]),
              all_vs_static=diff({k:run[k][VLA]["records"] for k in PANELS}),all_vs_G0=diff(g0),
              drawer_vs_flat=delta(z[B],run[B][FLAT]["records"]),
              rehearsal_vs_prior=delta(z[C],pri,"success","att2_","att2_"))
    lower = dict(all_vs_7d3=[(k,-v) for k,v in diff(stages["7D-3"],"damaged")],
                 b_vs_no_impulse=delta(interventions["no_impulse_b"],z[B],"damaged"),
                 c2_vs_no_impulse=delta(interventions["no_impulse_c_attempt2"],z[C],"damaged","","att2_"),
                 all_vs_7d2=[(k,-v) for k,v in diff(stages["7D-2"],"damaged")],
                 b_vs_no_prebrake=delta(interventions["no_prebrake_b"],z[B],"damaged"),
                 b_vs_no_local=delta(interventions["no_local_b"],z[B],"damaged"),
                 b_vs_raw=delta(interventions["raw_cmd_local_b"],z[B],"damaged"),
                 c2_vs_prior=delta(pri,z[C],"damaged","att2_","att2_"),
                 c2_vs_no_prebrake=delta(interventions["no_prebrake_c_attempt2"],z[C],"damaged","","att2_"),
                 c2_vs_raw=delta(interventions["raw_cmd_local_c_attempt2"],z[C],"damaged","","att2_"))
    source = {p.name:sha(p) for _,p,_ in VERSIONS}
    src = dict(inputs=source, tests=adjust(vs), damage_reductions=adjust(lower))
    for k in ("tests","damage_reductions"):
        assert src[k] == audited[k], (src[k],audited[k])
    data["independent_statistics.json"] = src
    data["paired_holm.csv"] = [dict(family=k,contrast=key,** {field:(" ".join(map(str,v)) if field=="by_seed" else v)
                                            for field,v in stats.items()}) for k in ("tests","damage_reductions")
                                             for key,stats in src[k].items()]
    pairs = []
    def match(label, panel, test, pref="", otherpref=""):
        s,t = shapes(z[panel]),shapes(test)
        assert s.keys() == t.keys()
        for (seed,w),actual in s.items():
            cut = t[seed,w]
            row=dict(name=label, panel=SHORT[panel], seed=seed, world=w,
                     fixture=actual.get("body_mode", SHORT[panel]))
            for x in ("success","damaged"):
                row["full_"+x] = int(actual[pref+x])
                row["other_"+x] = int(cut[otherpref+x])
            pairs.append(row)
    for label, records in interventions.items():
        if label in ("adult_infant","infant_on_a"):
            continue
        if "_c_" in label:
            match(label,C,records, "att1_" if label.endswith("1") else "att2_")
        else:
            match(label,B if label.endswith("_b") else A,records)
    for n in (1,2):
        match(CONTROL+"_c_attempt"+str(n),C,g0[C], f"att{n}_", f"att{n}_")
    assert len(pairs)==800
    data["matched_cuts.csv"]=pairs
    details=[]
    for key in dict.fromkeys(d["name"] for d in pairs):
        group = [d for d in pairs if d["name"]==key]
        line = dict(test=key, n=len(group))
        for metric in ("success","damaged"):
            u,v = zip(*[(r["full_"+metric],r["other_"+metric]) for r in group])
            line["full_"+metric],line["other_"+metric]=sum(u),sum(v)
            line["full_only_"+metric]=sum(i>j for i,j in zip(u,v))
            line["other_only_"+metric]=sum(i<j for i,j in zip(u,v))
        details.append(line)
    data["cut_totals.csv"]=details



def indices(records):
    cursor = 0
    for row in records:
        yield cursor, cursor + 1
        cursor += 2 + row["persistence_trials"]


def decomposition(run, data):
    a = run[C][FULL]["records"]
    b = run[C][PRIOR]["records"]
    g = run["train_stats"]["meta"]["decoded"]
    rows = []
    obs = run["telemetry"]
    for i, (x,y,ix,iy) in enumerate(zip(a,b,indices(a),indices(b),strict=True)):
        assert x["world"] == y["world"]
        plan = run["planning_telemetry"][FULL][i]
        candidates = plan["shortlist"]
        idx = next(j for j, d in enumerate(candidates)
                   if d["parameters"] == plan["best_params"] and d["objective"] == plan["selected_j"])
        old, new = candidates[0], candidates[idx]
        prior, selected = map(lambda k: k["dynamics"],(old,new))
        # Without the shadow surcharge, same SPIBB margin. This is a fixed-slate
        # score sensitivity test, with no alternate trajectory inferred.
        raw = [q["dynamics"][0] for q in candidates]
        prem = int(np.argmax(raw)) if max(raw)-raw[0] > plan["decision_margin"] else 0
        assert new["shadow_debit"] >= 0 and old["shadow_debit"] == 0
        viable = sum(q["dynamics"][-1] for q in candidates)
        if viable and prior[-1]:
            assert selected[-1]
        if not selected[-1] and idx != 0:
            assert not viable and max(selected[-4:-2]) < max(prior[-4:-2])
        applied = obs[FULL+"/c"][ix[1]]
        reference = obs[PRIOR+"/c"][iy[1]]
        if idx == 0:
            assert applied == reference
        def val(j):
            return selected[j] - prior[j]
        prize = val(1)
        spread, cost, trust = -g[29]*val(2), -g[27]*val(3), -g[28]*val(4)
        survival = val(0) - val(-2)
        assert abs(prize+spread+cost+trust+survival-new["shadow_debit"]-
                   (plan["selected_j"]-plan["prior_j"])) < 2e-5
        rows.append(dict(seed=x["seed"], world=x["world"], body=x["body_mode"], selected=idx,
                  accepted=int(viable), prior_admissible=int(prior[-1]), chosen_admissible=int(selected[-1]),
                  shadow_changed_choice=int(prem!=idx), proposed=int(idx!=0), travel=prize, spread=spread,
                  force_penalty=cost, trust=trust, barrier=survival, shadow=-new["shadow_debit"],
                  advantage=plan["selected_j"]-plan["prior_j"], prior_early=prior[-4], early=selected[-4],
                  prior_full=prior[-3], full=selected[-3], first_won=int(x["att1_success"]),
                  won=int(x["att2_success"]), prior_won=int(y["att2_success"]),
                  broke=int(x["att2_damaged"]), prior_broke=int(y["att2_damaged"]),
                  peak_N=applied["peak_robot_N"], prior_peak_N=reference["peak_robot_N"],
                  break_glass=int(x["att2_collat"]), first_broken=int(x["att1_damaged"])))
    assert len(rows) == 40
    bucket = {}
    for body in ("peg_c","drawer_c"):
        rr = [r for r in rows if r["body"]==body]
        ident = lambda k: sum(x[k] for x in rr)
        bucket[body] = dict(n=len(rr), changed=ident("proposed"),
                    same=sum(x["selected"]==0 for x in rr),
                    success_gain=sum(x["won"]>x["prior_won"] for x in rr),
                    success_loss=sum(x["won"]<x["prior_won"] for x in rr),
                    new_break=sum(x["broke"]>x["prior_broke"] for x in rr),
                    avoided_break=sum(x["broke"]<x["prior_broke"] for x in rr),
                    broken_among_admitted=sum(x["broke"]*x["chosen_admissible"] for x in rr),
                    unsafe_prior=len(rr)-ident("prior_admissible"),
                    all_outside=sum(not x["accepted"] for x in rr), viable_shortlist=ident("accepted"),
                    cases_shadow_changed=ident("shadow_changed_choice"),
                    early_worse=sum(x["early"]>x["prior_early"] for x in rr),
                    full_worse=sum(x["full"]>x["prior_full"] for x in rr),
                    rescued_after_failure=sum(x["won"] and not x["first_won"] for x in rr),
                    lost_after_first=sum(x["first_won"] and not x["won"] for x in rr),
                    first_won=ident("first_won"), first_broken=ident("first_broken"), won=ident("won"),
                    prior_won=ident("prior_won"), broke=ident("broke"), prior_broke=ident("prior_broke"),
                    means={k:ident(k)/len(rr) for k in ("travel","force_penalty","spread","trust","barrier",
                         "shadow","advantage","early","prior_early","full","prior_full","peak_N","prior_peak_N")})
    data["planner_pairs.csv"] = rows
    data["dream_decomposition.json"] = dict(panels=bucket,
        convention="Selected minus prior, on identically resampled attempts. Risk terms are normalized model predictions. "
                   "Every shadow debit is nonnegative. Candidates beyond the safety envelope can only compete on risk.")


def mechanics(run, data):
    # Match the actual interventions to the same Full decision schedule/episode.
    store = run["mechanism_controls"]
    measurements = {**store["telemetry"],**run["telemetry"]}
    chron = read(W)["streams"]
    prior = read(D3_RESULTS)
    history = read(D3_RESULTS.parent/"witness_contacts.json")["streams"]
    detail = []
    def row(name, area, target, j, old=False, sub=0):
        rec = (history if old else chron)[target][j]
        m = (prior["telemetry"] if old else measurements)[target][j]
        if area == "A" or area == "B":
            idx = int(j)
            tag = "glass"
            column = "peak_fragile_N"
            group = area
        else:
            idx = sub
            group = run[C][FULL]["records"][sub]["body_mode"]
            tag = "robot45" if group=="peg_c" else "robot85"
            column = "peak_robot_N"
        ref = run[{"A":A, "B":B, "C":C}[area[0]]][FULL]["records"][idx]
        point = rec.get(tag, {})
        detail.append(dict(arm=name, area=area, fixture=group, seed=ref["seed"], world=ref["world"],
                    peak_N=m[column], peak_robot_N=m["peak_robot_N"], peak_glass_N=m["peak_fragile_N"],
                    ever_glass=int("glass" in rec), cross=int(tag in rec), event_t=point.get("frame0",-1),
                    substep=point.get("substep0",-1), first_force=point.get("first_substep_force_N",0.),
                    last_signal=point.get("before"), first_two_N=max(k[0] for k in rec["peak_first_two_N"]),
                    absolute_motion_work=m["motion_work"]))
    for short, arm in zip(LABELS, ARMS,strict=True):
        if arm not in (PRIOR, OPEN):
            for stage in ("a","b"):
                for j in range(30):
                    row(short,stage.upper(),arm+"/"+stage,j)
        for k,(i,j) in enumerate(indices(run[C][arm]["records"])):
            row(short,"C1",arm+"/c",i,sub=k)
            row(short,"C2",arm+"/c",j,sub=k)
    for k,(i,j) in enumerate(indices(prior[C][D3]["records"])):
        row("7D-3","C1",D3+"/c",i,True,k)
        row("7D-3","C2",D3+"/c",j,True,k)
    for stage in ("a","b"):
        for j in range(30):
            row("7D-3",stage.upper(),D3+"/"+stage,j,True)
    for key, case in store["results"].items():
        if key in ("adult_infant","infant_on_a"):
            continue
        label, panel = (key.split("_c_")[0], "C"+key[-1]) if "_c_" in key else (key[:-2],key[-1].upper())
        for k in range(len(case["records"])):
            row(label,panel,key,k,sub=k)
    for k,(i,j) in enumerate(indices(store[CONTROL+"_c"]["records"])):
        row(CONTROL,"C1",CONTROL+"_c",i,sub=k)
        row(CONTROL,"C2",CONTROL+"_c",j,sub=k)
    data["contact_pairs.csv"] = detail
    stats = []
    by = {}
    for r in detail:
        by.setdefault((r["area"],r["fixture"],r["arm"]),[]).append(r)
    for (stage, fixture, arm), group in by.items():
        peaks = np.array([r["peak_N"] for r in group])
        base = by[stage,fixture,"Full"]
        assert [r["world"] for r in group] == [r["world"] for r in base]
        diff = peaks - np.array([r["peak_N"] for r in base])
        stats.append(dict(panel=stage, fixture=fixture, arm=arm, n=len(group),
            mean_N=float(peaks.mean()), p50_N=float(np.median(peaks)), max_N=float(peaks.max()),
            p95_N=float(np.quantile(peaks,.95)), mean_excess_over_full_N=float(diff.mean()),
            below_full=int((diff<0).sum()), above_full=int((diff>0).sum()),
            exceed=sum(x["cross"] for x in group), cross_first_substep=sum(x["substep"]==0 for x in group),
            first_eight=sum(0<=x["event_t"]<8 for x in group),
            motion_proxy=sum(x["absolute_motion_work"] for x in group)/len(group)))
    data["contact_panels.csv"] = stats



def online_ast():
    from .. import v4_7d4_brain_agent as ag
    from ..planner import FeedbackRollout, EmptyHandController
    from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import InnateSpinalForceGuard, SpatialVision24x24Encoder
    from .. import sensory
    functions=[ag.incidence, ag.efference, sensory.shock, sensory.free_coeff, sensory.dynamic_coeff,
               sensory.simultaneous, sensory.hazard_parts, sensory.score_summary, sensory.summary_features, ag.limbs, ag.fast_zero, ag.equilibrium, ag.momentum_response, ag.local_response, ag.local_offset,
               ag.event_latch, ag.modulate, ag.move, FeedbackRollout.__init__, FeedbackRollout.command,
               EmptyHandController.__init__, EmptyHandController.__call__, InnateSpinalForceGuard.forward,
               SpatialVision24x24Encoder.encode_single]
    for owner, names in (
        (ag.DevelopmentalFastSlowCore,"fast_state slow_state recur affinity spinal motor_guard infant "
         "motor_features event_readout read_motor step decision control control_genes"),
        (ag.NativeBrainV4_7D4Agent,"act on_step_feedback set_state local_state")):
        functions.extend(getattr(owner,x) for x in names.split())
    report = {}
    for f in functions:
        syntax = ast.parse(textwrap.dedent(inspect.getsource(f)))
        count = [sum(isinstance(x,kind) for x in ast.walk(syntax)) for kind in
                 (ast.If,ast.IfExp,ast.Compare,ast.BoolOp)]
        assert not any(count), (f.__qualname__,count)
        report[f.__qualname__] = count
    lines = len(Path(ag.__file__).read_text().splitlines())
    assert lines<=550
    return dict(lines=lines,functions=report,order=["if","ternary","comparison","boolean"])



def expanded_scan():
    """Secondary post-opening check. Offline test and simulation readers are explicit."""
    base=Path(__file__).resolve().parents[1]
    devices=[]
    audit_files=("evaluation.py","audit_execution.py","audit_results.py","run_phase7d4_benchmark.py")
    banned=set(("_worlds spec target_pos block_pos latch_mode socket_offset damage_force_limit "
                "is_fragile push_thresh_range side_thresh_range qpos xpos xmat att1_success "
                "att1_damaged damaged_t progress_metric success damaged collateral_fragile_broken "
                "stage1_cleared Renderer body_mode high_inertia world_id suite _contact_forces_all_scene_3d "
                "_check_success").split())
    inspected=[]
    for path in sorted(base.glob("*.py")):
        tree=ast.parse(path.read_text())
        acts=path.name not in audit_files
        if acts:
            inspected.append(path.name)
        for node in ast.walk(tree):
            if acts and isinstance(node,ast.Attribute):
                assert node.attr not in banned, (path,node.lineno,node.attr)
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                f=node.func
                if isinstance(f.value,ast.Name) and f.value.id=="torch" and f.attr=="load":
                    assert any(kw.arg=="weights_only" and isinstance(kw.value,ast.Constant)
                               and kw.value.value is True for kw in node.keywords)
                    devices.append(dict(source=path.name,line=node.lineno))
    return dict(checked=inspected, torch_load_calls=devices, all_weights_only=True,
      excluded_eval=list(audit_files), forbidden_properties=sorted(banned),
      scope="Frozen top-level phase7d4 Python modules. Static attribute and direct torch.load calls only. Separate from the nine gates.")

def development(run, data):
    pins = read(R/"FROZEN.json")
    before = read(R/"upstream.before.json")
    assert before == read(R/"upstream.after.json")
    stamp = read(R/"PRIMARY_STARTED.json")
    assert stamp["frozen"] == sha(R/"FROZEN.json") and sha(MODEL)==stamp["model"]
    assert stamp["time"] > pins["unix_sec"]
    assert all(sha(CACHE/k)==v for k,v in pins["training"].items())
    assert all(sha(R/"meta"/k)==v for k,v in pins["meta_train"].items())
    data["pins_audit.json"]=dict(primary=stamp, frozen_at=pins["unix_sec"], source_files=len(pins["code"]),
          training_files=len(pins["training"]), meta_files=len(pins["meta_train"]), upstream=sha(R/"upstream.before.json"),
          release=before["release"], complete_hashes=len(before["files"]), manifests=len(before["archives"]),
          validated=before["validated"], plan=pins["plan"])
    data["online_ast.json"] = online_ast()
    data["expanded_static_checks.json"]=expanded_scan()
    blob = safe(MODEL)
    suite = materialize(blob)
    atom = blob["gene"]
    assert atom.dtype == torch.int8 and atom.numel()==32
    assert atom.numpy().tobytes()==(R/"meta/G3D.i8").read_bytes()
    agents = [suite.full_agent,suite.flat_agent,suite.unconstrained_agent]
    for ag in agents:
        assert torch.equal(ag.core.genome,torch.from_numpy(decode(atom.numpy())))
    baseline = blob["vision_base"]
    views = {k:blob[k]["vision"] for k in ("full","flat","unconstrained",*(q for q in blob if q.startswith("day1_")))}
    views["vla"]={k: blob["vla"]["vision_encoder."+k] for k in TRUNK}
    vision={}
    for key,tensor in ((k,baseline[k]) for k in TRUNK):
        assert all(torch.equal(x[key],tensor) for x in views.values())
        vision[key]=hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    data["frozen_vision_audit.json"]=dict(vision=vision, recipients=list(views),
                 calibrations={n:blob["train_stats"][n]["calibration"] for n in ("full","flat","unconstrained","vla")})
    modules={"motor_cortex":suite.full_agent.core,"spatial_vision":suite.full_agent.vision_encoder,
             "ensemble":suite.world_model,"prior":suite.prior_closed,"open_prior":suite.prior_open,
             "context":suite.ctx_encoder}
    scalar={k:sum(p.numel() for p in v.parameters()) for k,v in modules.items()}
    memory={k:sum(p.numel()*p.element_size() for p in v.parameters()) for k,v in modules.items()}
    summary=read(R/"meta/evolution.json")
    assert summary["G3D"]["core_scalars"]==scalar["motor_cortex"]
    assert 32*summary["G3D"]["bytes_per_byte"]==memory["motor_cortex"]
    data["compression.json"]=dict(online_parameter_scalars=scalar, parameter_bytes=memory,
        numerator="Full core parameters only, including protected and dormant synapses. No sensory/filter or WM credits.",
        denominator="32 signed int8 loci. The learned synapses, fixed anatomy, genome decoder and developmental data are still required.",
        gene_bytes=atom.numel(), expressed_f32_bytes=32*4, expressed_ratio=memory["motor_cortex"]/128,
        scalar_ratio=scalar["motor_cortex"]/32, raw_bytes_ratio=memory["motor_cortex"]/32,
        actual_checkpoint_bytes=MODEL.stat().st_size)
    assert sorted(run["global_sim_ledger"]["policy_exposure_by_arm"].values())==[3384]*4
    report = []
    for arm in (FULL,FLAT,UNC,VLA):
        a = read(CACHE/arm/"ledger.json")
        assert a["ledger"]["arm_train_episodes"] == {arm:1976}
        receipt = safe(CACHE/arm/"learner.pt")
        assert receipt["ledger"]["arm_train_episodes"][arm] == (3384 if arm==VLA else 2024)
        p = receipt["stats"]
        report.append(dict(arm=arm, infant=600,A=576,B=800,resample=48,C=1360,
                           total=3384,shared_visual=160,adapter_parameters=p["calibration"]["params"],
                           adapter_steps=p["calibration"]["steps"]))
    data["exposures.csv"]=report
    replay_data=[run,read(REPLAY),read(R/"witness_replay.json")]
    data["bit_comparison.json"] = dict(
        floating_leaf_policy="IEEE binary64, excluding only timing and run-specific accounting. Digests include raw sensor and command bytes.",
        executions=[dict(hash=sha(p),elapsed=x["elapsed_sec"], mode=x["mode"], threads=x["threads"],
                      timing=x["latency_ms"],physics=x["physical_this_run"],
                      FLOPs=x["compute_flops_split"], real_substeps=x["substeps"]["real_steps"],
                      shadow_substeps=x["substeps"]["shadow_steps"])
          for x,p in zip(replay_data,(OUT,REPLAY,R/"witness_replay.json"))],
        comparison=read(W)["comparison"])


def exports():
    run = read(OUT)
    torch.set_num_threads(1)
    audited = audit()
    data = {"replay_audit.json":audited,"witness_audit.json":timing_report()}
    stages = stage_tables(run, data)
    contrast(run,stages,audited,data)
    decomposition(run,data)
    from .paired_limits import compare, maturation
    compare(run,data)
    maturation(run,data)
    from .first_contact import compare_first
    compare_first(run,data)
    mechanics(run,data)
    from .calibration import calibration
    calibration(run,data)
    from .visual import draw
    draw(run,data)
    from .transient import transient
    transient(run,data)
    from .observability import contrast_observers
    contrast_observers(run,data)
    from .retention import retain
    retain(run,data)
    development(run,data)
    from .validation import check_batches, development_trail, substrate
    check_batches(data)
    development_trail(data)
    substrate(data)
    from .meta_attribution import development_boundary, evolution
    development_boundary(data)
    evolution(data)
    from .ancestry import verify
    verify(data)
    return data


def encode(name, obj):
    if name.endswith((".svg",".html")):
        return obj.encode()
    if name.endswith(".json"):
        return (json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+"\n").encode()
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(obj[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(obj)
    return buffer.getvalue().encode()


def validate_tables(write=False):
    """Verify every derived table by value, in addition to the outer hash envelope."""
    data=exports()
    for name,value in data.items():
        target=R/name
        desired=encode(name, value)
        if write:
            target.write_bytes(desired)
        if name.endswith(".json"):
            assert canonical(json.loads(desired))==canonical(read(target)), name
        else:
            assert target.read_bytes()==desired, name
    if write:
        from .history import check
        check(write)
    print("Tables verified", len(data), "worlds",len(data["paired_worlds.csv"]),
          "matched interventions",len(data["matched_cuts.csv"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    validate_tables(parser.parse_args().write)

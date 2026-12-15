"""Read the locked charge on actual observations. Separate prediction from replay.

The Newton record and the accepted-arm identifier occur only in this retrospective
audit. They are never supplied to the risk functions. Four pairings (old/new
recorded action history times old/new readout) avoid a survivor-population swap.
"""
from __future__ import annotations
from collections import defaultdict
import csv
import hashlib
import numpy as np
import torch
from ..collect import FULL, RESULTS, sha
from ..checkpoint import MODEL, safe
from ..audit_results import PANELS, D3_RESULTS, D3, read
from ..sensory import contact_history, summary_features, hazard_parts, SHOCK_NAMES, dose_profile
from .history import indices


def ranking(rows, score, key="over"):
    pos = [row[score] for row in rows if row[key]]
    neg = [row[score] for row in rows if not row[key]]
    margin = [np.sign(p-n) for p in pos for n in neg]
    wins = sum(int(v>0) for v in margin)
    ties = int(margin.count(0))
    n = len(margin)
    return dict(positive=len(pos),negative=len(neg),pairs=n,above=wins,ties=ties,
                auc=(wins+.5*ties)/n if n else None)


def keyed(rows, fields, key="over"):
    return {name:ranking(rows, name, key) for name in fields}


def old_reading(x, genome):
    # Archived readout, for the older comparator only. No old code is in the
    # deployment graph. Compute the exact older, sequence-wide second window.
    from native_embodied_brain_v4.phase7d3 import sensory as older
    actual = older.summary_features(x[1:], older.shock(x[:-1],x[1:]),x[0,22:26])
    cutaneous, kinetic = older.hazard_parts(actual)
    return genome[25]*cutaneous + genome[26]*kinetic


def scored(x,u,model):
    law=model["prior_closed"]["risk_law"]
    g=model["train_stats"]["meta"]["decoded"]
    signals=contact_history(x,u,model["world_model"]["inverse"])
    doses=summary_features(x[1:],signals,x[0,22:26])
    impact,press=hazard_parts(doses,law)
    return signals,doses,impact*g[25]/.52,press*g[26]/.60


def threshold(early,late,ce,cl):
    return int(early>ce or late>cl)


def table(source,run,name,root,previous,model):
    z=run[PANELS[2]][name]["records"]
    c=name+"/c"
    assert len(z)==40
    archive=root/"witness_public.npz"
    witness=read(root/"witness_contacts.json")
    assert sha(archive)==witness["public_sha256"]
    g=run["train_stats"]["meta"]["decoded"]
    doc=[]
    old_data=list(csv.DictReader((D3_RESULTS.parent/"risk_pairs.csv").open()))
    with np.load(archive,allow_pickle=False) as tape:
        for i,(trial,(_,second),plan) in enumerate(zip(z,indices(z),run["planning_telemetry"][name],strict=True)):
            rec=run["telemetry"][c][second]
            x,u=tape["cobs"][second],tape["cact"][second]
            assert hashlib.sha256(x.tobytes()).hexdigest()==rec["observations"]
            assert hashlib.sha256(u.tobytes()).hexdigest()==rec["actions"]
            x=torch.from_numpy(x[:,:26])
            u=torch.from_numpy(u)
            d3=old_reading(x,previous)
            signals,doses,impact,press=scored(x,u,model)
            d4=impact+press
            # Time-matched sensitivity check: pool all 119 transitions as one
            # window, exactly the time base of the archived second charge. This
            # is a readout on evidence only. It was not used by the planner.
            assert signals.shape[0] == 119
            pooled = doses.clone()
            pooled[2+len(SHOCK_NAMES):] = dose_profile(signals)
            a_ctx, b_ctx = hazard_parts(pooled,model["prior_closed"]["risk_law"])
            rates4=model["train_stats"]["meta"]["decoded"]
            all119 = a_ctx[1]*rates4[25]/.52 + b_ctx[1]*rates4[26]/.60
            # Real-world outcomes start here. Conditional on the selected second trial.
            fixture=trial["body_mode"]
            tag="robot85" if fixture=="drawer_c" else "robot45"
            physical=witness["streams"][c][second]
            over=physical.get(tag,{})
            window,secondary=(d3 if source=="7D-3" else d4).tolist()
            selected=next(j for j,v in enumerate(plan["shortlist"]) if v["parameters"]==plan["best_params"]
                          and v["objective"]==plan["selected_j"])
            dy=plan["shortlist"][selected]["dynamics"]
            prior=plan["shortlist"][0]["dynamics"]
            cap=[min(g[22],float(np.float32(prior[j])+np.float32(g[23]))) for j in (-4,-3)]
            row=dict(source=source,seed=trial["seed"],world=trial["world"],fixture=fixture,
                  admitted=int(dy[-1]),selected=selected,changed=int(selected!=0),won=int(trial["att2_success"]),
                  broke=int(trial["att2_damaged"]),over=int(bool(over)),actual_first_t=over.get("frame0",-1),
                  actual_first_substep=over.get("substep0",-1),physical_N=rec["peak_robot_N"],
                  upper_early=dy[-4],upper_full=dy[-3],upper_max=max(dy[-4:-2]),predicted_cost=dy[3],
                  sensed_early=window,sensed_full=secondary,sensed_max=max(window,secondary),
                  cap_early=cap[0],cap_full=cap[1],paired_alarm=threshold(window,secondary,*cap),
                  absolute_alarm=threshold(window,secondary,g[22],g[22]),
                  measured_d3_early=float(d3[0]),measured_d3_full=float(d3[1]),measured_d3_max=float(d3.max()),
                  measured_d4_early=float(d4[0]),measured_d4_late=float(d4[1]),measured_d4_max=float(d4.max()),
                  measured_d4_impact=float(impact.sum()),measured_d4_pressure=float(press.sum()),
                  measured_d4_all119=float(all119),measured_d4_sum=float(d4.sum()),skin=float(signals[:,0].max()),
                  Ikin=float(signals[:,2].max()),tonic=float(signals[:,13].max()))
            if source=="7D-3":
                archived=old_data[i]
                assert archived["world"]==row["world"] and row["over"]==int(archived["over"])
                for field in ("sensed_early","sensed_full","upper_full","upper_early","physical_N"):
                    assert float(archived[field])==row[field],(i,field,archived[field],row[field])
            else:
                labels=["progress_last","progress_peak"]+[t+k for t in ("early_","late_") for k in SHOCK_NAMES]
                for label,a,b in zip(labels,dy[5:39],doses.tolist(),strict=True):
                    row["seen_"+label]=b
                    row["pred_"+label]=a
            doc.append(row)
    return doc


def rates(a,test):
    tp=sum(r["over"]*r[test] for r in a)
    fp=sum((1-r["over"])*r[test] for r in a)
    return dict(tp=tp,fp=fp,fn=sum(r["over"] for r in a)-tp,tn=sum(1-r["over"] for r in a)-fp)


@torch.inference_mode()
def calibration(run,data):
    torch.set_num_threads(1)
    previous=read(D3_RESULTS)
    model=safe(MODEL)
    former=previous["train_stats"]["meta"]["decoded"]
    rows=table("7D-4",run,FULL,RESULTS,former,model)
    old=table("7D-3",previous,D3,D3_RESULTS.parent,former,model)
    assert [r["world"] for r in rows]==[r["world"] for r in old]
    data["risk_pairs.csv"]=rows
    data["risk_fixed_history.csv"]=[{k:r[k] for k in old[0]} for r in old+rows]
    buckets=defaultdict(list)
    for row in old+rows:
        buckets[row["source"]+"/"+row["fixture"]].append(row)
    scores=("upper_early","upper_full","upper_max","predicted_cost","sensed_early","sensed_full",
            "sensed_max","measured_d3_full","measured_d3_max","measured_d4_late","measured_d4_max",
            "measured_d4_all119","measured_d4_sum","measured_d4_impact","measured_d4_pressure","skin","Ikin","tonic")
    result={}
    for key,rr in buckets.items():
        assert len(rr)==20
        result[key]=dict(n=len(rr),admitted=sum(r["admitted"] for r in rr),
            over=sum(r["over"] for r in rr),damaged=sum(r["broke"] for r in rr),
            over_but_admitted=sum(r["over"]*r["admitted"] for r in rr),
            over_but_applied_outside=sum(r["over"]*(1-r["admitted"]) for r in rr),
            first_substep=sum(r["actual_first_substep"]==0 for r in rr),
            calibration=keyed(rr,scores),paired_alarm=rates(rr,"paired_alarm"),
            absolute_alarm=rates(rr,"absolute_alarm"),
            conditional_by_seed_omitted={str(seed):keyed([r for r in rr if r["seed"]!=seed],
                  ("upper_full","measured_d3_full","measured_d4_late","measured_d4_max","measured_d4_all119"))
                  for seed in range(8100,8105)})
    assert result["7D-3/drawer_c"]["calibration"]["sensed_full"]["auc"]==.078125
    data["risk_calibration.json"]=dict(scope="Conditional on 20 selected second attempts per device and version. "
        "The older second score covers all ticks and the new second score is post-onset (8 onward). "
        "The diagnostic all119 column instead pools the 119 transitions once with the new late coefficients. "
        "Max covers both windows. The upper score is a decision-time forecast before relayout. "
        "Measured quantities use 119 public transitions, never physics labels or the 120th command result. "
        "Newton traces define the binary endpoint for this audit only. An outside candidate can still be "
        "used when the entire set is unsafe. A single class gives null. No model fitting.",
        paired_inputs="Each row in risk_fixed_history.csv is rescored with both versions of the sensory charge.",
        results=result)

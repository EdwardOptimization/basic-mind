"""After opening only: sensory model risk vs. actual event incidence, on existing recordings."""
from __future__ import annotations
import numpy as np
import torch
from ..audit_results import PANELS
from ..collect import FULL, RESULTS
from ..sensory import shock, summary_features, hazard_parts
from .summarize import indices


def auc(reference, label):
    a, b = np.array([x for x,y in zip(reference,label) if y]), np.array([x for x,y in zip(reference,label) if not y])
    if a.size*b.size == 0:
        return None
    return float(((a[:,None] > b).astype(float)+.5*(a[:,None]==b)).mean())


@torch.no_grad()
def calibration(run, data):
    cases = run[PANELS[-1]][FULL]["records"]
    uptake = run["train_stats"]["meta"]["decoded"]
    observations = []
    labels = ("progress_last", "progress_peak", "early_load", "early_rise", "early_speed_loss",
              "full_load","full_rise","full_speed_loss", "early_x","early_y","early_z","full_x","full_y","full_z")
    contact = {(x["seed"],x["world"]):x for x in data["contact_pairs.csv"] if
               x["area"]=="C2" and x["arm"]=="Full"}
    with np.load(RESULTS/"witness_public.npz", allow_pickle=False) as archive:
        trials = archive["cobs"][:,:,:26]
        for i,(case,(_,pos),plan,row) in enumerate(zip(cases,indices(cases),run["planning_telemetry"][FULL],
                                                        data["planner_pairs.csv"],strict=True)):
            reading = torch.from_numpy(trials[pos])
            observed = summary_features(reading[1:],shock(reading[:-1],reading[1:]),reading[0,22:26])
            load, speed = hazard_parts(observed)
            proxy = uptake[25]*load + uptake[26]*speed
            first = contact[case["seed"],case["world"]]
            dyn = plan["shortlist"][row["selected"]]["dynamics"]
            record = dict(seed=case["seed"],world=case["world"],fixture=case["body_mode"],
                   admitted=int(dyn[28]), changed=row["proposed"], won=row["won"],
                   broke=row["broke"], over=first["cross"], actual_first_t=first["event_t"],
                   actual_first_substep=first["substep"], physical_N=first["peak_robot_N"],
                   upper_early=dyn[25], upper_full=dyn[26], sensed_early=float(proxy[0]), sensed_full=float(proxy[1]))
            # A descriptive oracle-input audit, never a new planner candidate or physical test.
            # Keep the frozen prior's limits. A single realized history has no ensemble spread.
            for window in ("early", "full"):
                cap=min(uptake[22],row["prior_"+window]+uptake[23])
                record["cap_"+window]=cap
                record["absolute_alarm_"+window]=int(record["sensed_"+window]>uptake[22])
                record["paired_alarm_"+window]=int(record["sensed_"+window]>cap)
            for name,p,u in zip(labels,dyn[5:19],observed.tolist(),strict=True):
                record["pred_"+name]=p
                record["seen_"+name]=u
            observations.append(record)
    assert len(observations)==40
    data["risk_pairs.csv"]=observations
    report = {}
    for label in ("drawer_c","peg_c"):
        bucket = [x for x in observations if x["fixture"]==label]
        def get(k):
            return [x[k] for x in bucket]
        report[label] = dict(
            n=len(bucket), admitted=sum(get("admitted")), all_broken=sum(get("broke")),
            crossed_robot=sum(get("over")),
            over_but_admitted=sum(t["over"]*t["admitted"] for t in bucket),
            first_substep=sum(t["actual_first_substep"]==0 for t in bucket),
            summary={k:dict(forecast=float(np.mean(get("pred_"+k))),
                observed=float(np.mean(get("seen_"+k))), mae=float(np.abs(np.array(get("pred_"+k))-get("seen_"+k)).mean()))
                for k in labels},
            discrimination={k:auc(get(k),get("over")) for k in
               ("upper_early","upper_full","sensed_early","sensed_full","pred_full_load","seen_full_load")},
            hindsight={mode: {subset: dict(n=len(group), flags=sum(
                      max(t[mode+"_alarm_early"], t[mode+"_alarm_full"]) for t in group))
                      for subset,group in (("over",[q for q in bucket if q["over"]]),
                                           ("in_limit",[q for q in bucket if not q["over"]]))}
                      for mode in ("absolute","paired")},
            higher_than_predicted=sum(t["sensed_full"]>t["upper_full"] for t in bucket))
    data["risk_calibration.json"]=dict(
        scope="Descriptive, conditional on choice. Per-world second attempts only. Sensor recordings cover 119 transitions, so omit the last post-command observation. The 120-step forecast used first-attempt state before layout resampling. This is an end-to-end diagnostic, not a matched-state validation. AUC is undefined without both classes. Public sensory charge excludes the actual privileged Newton reading. Hindsight flags score a single measured course (no ensemble spread), retaining the original absolute bound or both original caps including the prior comparison. These flags do not modify selection or show the payoff of a new policy.",
        results=report)

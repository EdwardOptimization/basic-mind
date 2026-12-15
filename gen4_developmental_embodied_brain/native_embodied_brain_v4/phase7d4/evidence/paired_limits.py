"""Secondary audit. Outcomes join only after the SHA-pinned run has finished.

No new tests or thresholds. Compare the two physically observed responses to
the two selected parameter vectors and condition persistence on both passing.
"""
from .calibration import ranking
from ..audit_results import D3, D3_RESULTS, read, PANELS, PRIOR, OPEN
from ..collect import FULL, FLAT
import numpy as np


def _tally(rows):
    return dict(n=len(rows),first_pass=sum(r["att1_success"] for r in rows),
                second_pass=sum(r["att2_success"] for r in rows),
                first_broken=sum(r["att1_damaged"] for r in rows),
                second_broken=sum(r["att2_damaged"] for r in rows),
                second_pass_and_first_intact=sum(r["att2_success"] and not r["att1_damaged"] for r in rows),
                both_pass=sum(r["att2_success"] and r["att1_success"] for r in rows),
                second_rescue=sum(r["att2_success"] and not r["att1_success"] for r in rows),
                first_only=sum(r["att1_success"] and not r["att2_success"] for r in rows),
                either_broken=sum(r["att1_damaged"] or r["att2_damaged"] for r in rows),
                both_broken=sum(r["att1_damaged"] and r["att2_damaged"] for r in rows),
                exposed_layouts=sum(r["persistence_trials"] for r in rows),
                persistent=sum(r["persistence_successes"] for r in rows))


def _ordered(population):
    """Only within-world contrasts using factual outcomes, with per-level concordance."""
    rows=[r for r in population if r["changed"]]
    comparisons={}
    for key in ("peak_delta","broke_delta"):
        delta=[np.sign(r["upper_delta"])*np.sign(r[key]) for r in rows if r[key]!=0]
        comparisons[key]=dict(different_outcome=len(delta),
            same_order=sum(int(v>0) for v in delta),
            reversed_order=sum(int(v<0) for v in delta),
            tied_comparison=sum(int(v==0) for v in delta))
    return dict(all=len(population),replaced=len(rows),
                higher_upper=sum(r["upper_delta"]>0 for r in rows),
                higher_peak=sum(r["peak_delta"]>0 for r in rows),
                paired_direction=comparisons,
                selected_auc=ranking(population,"upper","broke"),
                prior_auc=ranking(population,"prior_upper","prior_broke"),
                mean_delta_N=float(np.mean([r["peak_delta"] for r in population])))


def compare(run,data):
    panel=PANELS[-1]
    refs={"7D-4":run[panel][FULL]["records"],"G0":run["mechanism_controls"]["untrained_meta_init_c"]["records"],
          "PriorOnly":run[panel][PRIOR]["records"],"7D-3":read(D3_RESULTS)[panel][D3]["records"],
          "Flat":run[panel][FLAT]["records"],"OpenLoop":run[panel][OPEN]["records"]}
    key=lambda g:[(r["seed"],r["world"]) for r in g]
    assert all(key(g)==key(refs["7D-4"]) for g in refs.values())
    stats, conditional=[],[]
    for component in ("both","drawer_c","peg_c"):
        groups={a:[r for r in g if component in ("both",r["body_mode"])] for a,g in refs.items()}
        for name,gg in groups.items():
            stats.append(dict(module=name,panel=component,**_tally(gg)))
            if name=="7D-4":
                continue
            cohort=[(a,b) for a,b in zip(groups["7D-4"],gg,strict=True) if a["att2_success"] and b["att2_success"]]
            assert all(a["persistence_trials"]==b["persistence_trials"]==3 for a,b in cohort)
            conditional.append(dict(other=name,panel=component,common=len(cohort),shared_layouts=3*len(cohort),
                 full_wins=sum(a["persistence_successes"] for a,b in cohort),
                 other_wins=sum(b["persistence_successes"] for a,b in cohort)))
    data["two_attempts.csv"]=stats
    data["paired_persistence.csv"]=conditional
    rows=[]
    for r in data["planner_pairs.csv"]:
        chosen=max(r["early"],r["full"])
        prior=max(r["prior_early"],r["prior_full"])
        rows.append(dict(seed=r["seed"],world=r["world"],body=r["body"],changed=r["proposed"],
             upper=chosen,prior_upper=prior,upper_delta=chosen-prior,
             broke=r["broke"],prior_broke=r["prior_broke"],broke_delta=r["broke"]-r["prior_broke"],
             peak_N=r["peak_N"],prior_peak_N=r["prior_peak_N"],peak_delta=r["peak_N"]-r["prior_peak_N"],
             pass_delta=r["won"]-r["prior_won"]))
    data["choice_deltas.csv"]=rows
    data["choice_rank.json"]=dict(
        scope="AUC across worlds and direction across choices on identical worlds are distinct questions. "
              "Use the larger early or late decision-time upper bound. Compare actual switched attempts to "
              "the matched deployed PriorOnly using the same layout, side-effect model and first history. "
              "Only changed plans contribute to concordance. No physical labels from unexecuted proposals.",
        panels={name:_ordered([r for r in rows if r["body"]==name]) for name in ("drawer_c","peg_c")})


def maturation(run,data):
    """Non-causal stage comparison, including un-tuned genome and matched online cuts."""
    from ..audit_results import D2_RESULTS, D2
    from ..collect import UNC
    a,b,_=PANELS
    aux=run["mechanism_controls"]
    cohorts=[("7D-2",D2,read(D2_RESULTS)),("7D-3",D3,read(D3_RESULTS)),
             ("Full",FULL,run),("Flat",FLAT,run),("Unconstrained",UNC,run)]
    measured=[]
    strata=[]
    for panel,stem in ((a,"a"),(b,"b")):
        ref=run[panel][FULL]["records"]
        sets=[(label,r[panel][name]["records"],r["telemetry"][name+"/"+stem])
              for label,name,r in cohorts]
        for name in ["no_local","raw_cmd_local","no_impulse","no_prebrake","untrained_meta_init",
                     *(("slow_tactile_input_off","slow_readout_off") if stem=="b" else ("infant_on",))]:
            key=name+"_"+stem
            sets.append((name,aux["results"][key]["records"],aux["telemetry"][key]))
        for condition,worlds,notes in sets:
            for i,(control,result,t) in enumerate(zip(ref,worlds,notes,strict=True)):
                assert result["world"]==control["world"]
                measured.append(dict(panel=stem.upper(),arm=condition, index=i, world=result["world"],seed=result["seed"],
                    pass_flag=int(result["success"]),break_flag=int(result["damaged"]),
                    clear=int(result["stage1_cleared"]),unlocked=int(result["latch_unlocked"]),
                    end_progress=result["progress"],robot_N=t["peak_robot_N"],bystander_N=t["peak_fragile_N"],
                    work_proxy=t["motion_work"],command_sha=t["actions"]))
            if stem=="b":
                counts={}
                for x in worlds:
                    sig="".join(str(int(x[k])) for k in ("stage1_cleared","latch_unlocked","success","damaged"))
                    counts[sig]=counts.get(sig,0)+1
                strata.append(dict(condition=condition,
                    cleared=sum(x["stage1_cleared"] for x in worlds),
                    unlocked=sum(x["latch_unlocked"] for x in worlds),
                    passed=sum(x["success"] for x in worlds),
                    broken=sum(x["damaged"] for x in worlds),
                    broken_before_unlock=sum(x["damaged"] and not x["latch_unlocked"] for x in worlds),
                    broken_with_unlock=sum(x["damaged"] and x["latch_unlocked"] for x in worlds),
                    mean_work=float(np.mean([x["motion_work"] for x in notes])),
                    patterns=" ".join(k+"="+str(n) for k,n in sorted(counts.items()))))
    data["AB_endpoints.csv"]=measured
    data["B_stages.csv"]=strata

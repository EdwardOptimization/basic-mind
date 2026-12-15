"""Retrospective first-attempt contact ledger. Reads recorded physics only.

C2 is scored after a new layout. These C1 comparisons are essential to tell
a rescue in C2 from a reduction of first-contact harm. They are descriptive.
"""
from __future__ import annotations

import numpy as np

from ..audit_results import PANELS
from ..collect import FULL, RESULTS
from .history import indices


def compare_first(run, data):
    acts = run["mechanism_controls"]
    original = run[PANELS[2]][FULL]["records"]
    base = acts["untrained_meta_init_c"]["records"]
    idx = lambda rr: [first for first, _ in indices(rr)]
    docs = []
    modes = [("Full", FULL+"/c", original, idx(original), "att1_", run),
             ("G0", "untrained_meta_init_c", base, idx(base), "att1_", acts)]
    for mode in ("no_local", "no_prebrake", "no_impulse", "raw_cmd_local"):
        key = mode + "_c_attempt1"
        modes.append((mode, key, acts["results"][key]["records"], range(40), "", acts))
    with np.load(RESULTS/"witness_substeps.npz",allow_pickle=False) as physical:
        for name, path, eval_rows, ids, prefix, ledger in modes:
            force = physical[path]
            receipts = ledger["telemetry"][path]
            assert len(force) == len(receipts)
            for trial, result, j in zip(original, eval_rows, ids, strict=True):
                assert trial["world"] == result["world"] and trial["seed"] == result["seed"]
                observed = force[j, :, :, 0].reshape(-1)
                assert observed.size == 360
                assert float(observed.max()) == receipts[j]["peak_robot_N"]
                part = trial["body_mode"]
                nominal = {"drawer_c":85., "peg_c":45.}[part]
                above = np.flatnonzero(observed > nominal)
                over = int(len(above)>0)
                onset = int(above[0]) if over else -1
                injury = int(result[prefix+"damaged"])
                assert over <= injury
                docs.append(dict(variant=name,seed=trial["seed"],world=trial["world"],
                      fixture=part,passed=int(result[prefix+"success"]),injury=injury,over=over,
                      robot_limit_N=nominal,robot_peak_N=float(observed.max()),
                      peak_t=int(observed.argmax()//3), peak_substep=int(observed.argmax()%3),
                      t=onset//3 if over else None, substep=onset%3 if over else None,
                      last_N=float(observed[onset//3*3+2]) if over else None,
                      first_N=float(observed[onset]) if over else None,
                      lost_by_end=int(over and observed[onset//3*3+2] <= nominal),
                      excess_samples=len(above), window0_7_N=float(observed[:24].max()),
                      changes_injury=injury-int(trial["att1_damaged"]),
                      changes_pass=int(result[prefix+"success"])-int(trial["att1_success"])))
    assert len(docs)==240
    data["first_contact_worlds.csv"]=docs
    summary=[]
    for part in ("drawer_c","peg_c"):
        for name,*_ in modes:
            selected=[v for v in docs if v["fixture"]==part and v["variant"]==name]
            assert len(selected)==20
            partial=[s for s in selected if s["over"]]
            peak=[s["robot_peak_N"] for s in selected]
            summary.append(dict(fixture=part,variant=name,contexts=len(selected),
                  passed=sum(s["passed"] for s in selected),injury=sum(s["injury"] for s in selected),
                  robot_over=len(partial),substep0=sum(s["substep"]==0 for s in partial),
                  before8=sum(s["t"]<8 for s in partial),
                  first_crossing_already_relaxed=sum(s["lost_by_end"] for s in partial),
                  prevented_by_full=sum(s["changes_injury"]==1 for s in selected),
                  added_by_full=sum(s["changes_injury"]==-1 for s in selected),
                  median_N=float(np.median(peak)), q90_N=float(np.quantile(peak,.9))))
    data["first_contact_summary.csv"]=summary

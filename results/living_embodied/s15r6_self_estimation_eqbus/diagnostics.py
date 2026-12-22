"""Descriptive summaries only. No optimization or additional hypothesis tests."""
import runtime
from pipeline import dump, digest, arms
import json
from pathlib import Path
import numpy as np

def derive(rec,P):
    d={}
    for i,a in enumerate(arms):
        entry=d[a]={}
        by_arena=P[i,...,45].sum(0).astype(int)
        entry["passed_by_arena"]=by_arena.tolist()
        entry["passed_quad"]=int(by_arena[:3].sum())
        entry["passed_nonquad"]=int(by_arena[3:].sum())
        entry["passed"]=int(by_arena.sum())
        entry["hits_by_direction"]=P[i,...,:42].reshape(32,5,6,7)[...,6].sum((0,1)).astype(int).tolist()
        entry["waypoint_pass_seed_delta_vs_A"]=np.sign(P[i,...,45].sum(1)-P[0,...,45].sum(1)).astype(int).tolist()
        if i in [2,3,5,6,7]:
            seen=int(rec[i,...,21].sum())
            total=rec[i,...,21].size*50
            blind=float(rec[i,...,22].sum())
            visible=float(rec[i,...,20].sum()*50-blind)
            entry["td"]=dict(observed=seen,blind=total-seen,visible_mean_abs=visible/seen,
                            blind_mean_abs=blind/(total-seen) if total>seen else None,
                            blind_share_of_abs_sum=blind/(visible+blind))
        if i in [1,3,5,7]:
            entry["dq_end"]={}
            for t in [60,300,330]:
                weights=np.concatenate([rec[i,:,f,t-1,29:29+n].ravel() for f,n in enumerate([8,8,8,6,12])])
                entry["dq_end"][str(t)]=dict(n=len(weights),positive=int((weights>0).sum()),
                    negative=int((weights<0).sum()),median=float(np.median(weights)),mean_abs=float(np.mean(abs(weights))))
    return d

if __name__=="__main__":
    if Path("tmp/records.npy").exists():
        r=np.load("tmp/records.npy")
    else:
        from pipeline import run,compile_native,blindgenes
        _,r,_,_=run(compile_native("diagnostic_replay"),True,blindgenes())
    P=np.load("raw/blind.npz")["probe"]
    assert [digest(r),digest(P)]==json.loads(Path("raw/blind.json").read_text())["sha"][1:]
    dump("results/diagnostics.json",derive(r,P))

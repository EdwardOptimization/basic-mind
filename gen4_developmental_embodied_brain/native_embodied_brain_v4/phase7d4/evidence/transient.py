"""Blind score is immutable. This post hoc analysis reconstructs a frozen ensemble on its recorded inputs.

Do not pass facts from the second attempt to the first decision. Feedback of the actual
second record is used only to locate model error after the real trials have finished.
"""
from __future__ import annotations
import numpy as np
import torch
from ..collect import FULL, RESULTS
from ..sensory import D_H, M, observed, shock, free_coeff, contact_history, D_IMPACT
from ..planner import simulated_forecast
from ..checkpoint import safe, MODEL, materialize
from ..audit_results import PANELS
from .history import indices


@torch.no_grad()
def same_law_different_input(suite,x1,u1,x2,u2,theta):
    """Three versions of the *same* sensory predictor, no planning and no physics."""
    ag=suite.full_agent
    ctx=suite.ctx_encoder(x1,u1)
    n=len(x1)
    wm=suite.world_model
    # True public re-layout is deliberately unavailable during selection.
    forecasts={}
    for name,x0 in (("historical",x1[:,0]),("new_initial",x2[:,0])):
        dyn=wm.start(ctx,x0)
        signals=simulated_forecast(dyn,x0,theta,ag)
        forecasts[name]=signals
    # Teacher-forced, each of the 119 observable transitions on the actual second attempt.
    dyn=wm.start(ctx,x2[:,0])
    h=torch.zeros(M,n,D_H)
    forced=[]
    coeff=free_coeff(x2[:,0,21:22],dyn.inverse)
    for t in range(119):
        x=x2[:,t].expand(M,-1,-1)
        u=u2[:,t].expand(M,-1,-1)
        nxt,impulse,running,h=dyn.tick(x,u,h)
        forced.append(torch.cat((nxt,.5*(impulse+shock(x,u,nxt,coeff)),running,u),-1))
    forecasts["forced"]=torch.stack(forced,2)
    return forecasts


@torch.no_grad()
def transient(run,data):
    torch.set_num_threads(1)
    suite=materialize(safe(MODEL))
    agent=suite.full_agent
    cases=run[PANELS[2]][FULL]["records"]
    first,second=zip(*indices(cases))
    with np.load(RESULTS/"witness_public.npz",allow_pickle=False) as bank:
        obs,act=bank["cobs"],bank["cact"]
        def streams(ix):
            # Match the real encoder batch shape, one 120-frame trajectory per call.
            pairs = [observed(agent.vision_encoder,obs[k],act[k]) for k in ix]
            return tuple(torch.stack(channel,0) for channel in zip(*pairs,strict=True))
        x1,u1=streams(first)
        x2,u2=streams(second)
    theta=torch.tensor([item["best_params"] for item in run["planning_telemetry"][FULL]])
    assert len(x2)==len(x1)==40
    forecasts=same_law_different_input(suite,x1,u1,x2,u2,theta)
    actual=contact_history(x2,u2,suite.world_model.inverse)
    events=data["risk_pairs.csv"]
    rows=[]
    with np.load(RESULTS/"witness_substeps.npz",allow_pickle=False) as p:
        loads=p[FULL+"/c"][list(second),:119,:,0]
        for i,(trial,event) in enumerate(zip(cases,events,strict=True)):
            assert event["world"]==trial["world"]
            t=event["actual_first_t"] if event["over"] else int(loads[i].max(-1).argmax())
            if t >=119:
                continue
            j=slice(max(0,t-2), min(119,t+3))
            point=dict(world=event["world"],fixture=event["fixture"],onset_or_peak=t,over=event["over"],
                       robot_peak_N=float(loads[i].max()), robot_step_N=float(loads[i,t].max()),
                       sensed_load=float(actual[i,t,0]), sensed_rise=float(actual[i,t,1]),
                       sensed_Ikin=float(actual[i,t,2]),
                       sensed_window_load=float(actual[i,j,0].amax()),
                       sensed_window_rise=float(actual[i,j,1].amax()),
                       sensed_window_Ikin=float(actual[i,j,2].amax()))
            for d,k in ((8,"stall"), (12,"persistent"), (13,"compression"), (3,"impulse")):
                point["sensed_"+k]=float(actual[i,t,d])
                point["sensed_window_"+k]=float(actual[i,j,d].amax())
            for name,trace in forecasts.items():
                assert torch.isfinite(trace).all()
                wave=trace[:,i,:119,42:42+D_IMPACT]
                for d,k in ((0,"load"), (1,"rise"), (2,"Ikin"), (8,"stall"), (12,"persistent"), (13,"compression"), (3,"impulse")):
                    point[name+"_"+k]=float(wave[:,t,d].mean())
                    point[name+"_best_"+k]=float(wave[:,j,d].amax())
                point[name+"_error_v"]=float((x2[i,t+1,5:8]-trace[:,i,t,5:8].mean(0)).abs().mean())
                point[name+"_error_u"]=float((u2[i,t]-trace[:,i,t,-4:].mean(0)).abs().mean())
            rows.append(point)
    groups={}
    for body in ("drawer_c","peg_c"):
        for label in ("all","over"):
            subset=[r for r in rows if r["fixture"]==body and (label=="all" or r["over"])]
            if subset:
                groups[body+"/"+label]=dict(n=len(subset),mean={name:float(np.mean([a[name] for a in subset]))
                         for name in rows[0] if name not in ("world","fixture")})
    data["timing_error.csv"]=rows
    data["timing_error.json"]=dict(simulator_calls=0,n_available=len(rows),summary=groups,
        scope="Second attempt only. Fixed selected theta, first-trial conditioning. First true overload, else peak among 119 observable transitions. Window maxima cover +/-2 ticks over all five members. Historical model is an independent 40-row batched readout, not the 128-proposal scoring tensor. new_initial uses the actual initial sensor after relayout. forced also uses actual commands and current velocity. Neither is available at planning time. No counterfactual outcome or new reward is inferred.")

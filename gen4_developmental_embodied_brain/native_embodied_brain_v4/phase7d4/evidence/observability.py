"""Passive matched-history tests of conditional visibility, time order and censoring.

Only the three public input streams are supplied to estimate(). No physics queries,
candidate changes, gradient updates or post hoc choice of a detector threshold.
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from ..audit_results import D3, D3_RESULTS, PANELS, read
from ..collect import FULL, RESULTS
from ..checkpoint import safe, MODEL, materialize
from ..v4_7d4_brain_agent import fast_zero, local_response, efference
from ..sensory import dynamic_coeff, summary_features, hazard_parts, shock
from .history import indices
from .calibration import keyed


def estimate(x, u, core, law):
    """Observer on a fixed motor history. The matrix features affect W only.
    Neither the fast matrix nor the learned command is used to replace u."""
    n=len(x)
    state=fast_zero((n,))
    h=np.zeros((n,48),np.float32)
    bank=core.response.numpy()
    curves=[]
    for t in range(119):
        a, b, cmd = x[:,t,:22], x[:,t+1,:22], u[:,t]
        hold, evidence = state[2], state[4]
        pred, impulse = efference(a,cmd,b,hold,evidence,bank)
        before=state[-1].copy()
        post=local_response(a,cmd,b,h,state,bank,1.,.88,1.,core.g)
        shadow=local_response(a,cmd,b,h,state,bank,1.,.88,1.,core.g,impulse_on=0.)
        coeff=dynamic_coeff(torch.from_numpy(evidence),core.response)
        sensory=shock(torch.from_numpy(a),torch.from_numpy(cmd),torch.from_numpy(b),coeff,
                      torch.from_numpy(hold[:,:3])).numpy()
        np.testing.assert_allclose(sensory[:,2],impulse[:,:3].max(-1),rtol=2e-5,atol=2e-6)
        curves.append(dict(vhat=pred[:,:3],impulse=impulse[:,:3],response=sensory,
            phase=post[-2][:,:3],caution=post[7][:,:3],pulse=before[:,:3],
            pulse_next=post[-1][:,:3],hold_protected=abs(post[2]-shadow[2])[:,:3],
            lost_abs=np.maximum(0.,abs(a[:,5:8])-abs(b[:,5:8])),
            recoil=(np.sign(pred[:,:3])*b[:,5:8]<0),hold=hold[:,:3]))
        state=post
    result={name:np.stack([c[name] for c in curves],axis=1) for name in curves[0]}
    ts=torch.from_numpy(x[:,1:,:26])
    readings=summary_features(ts,torch.from_numpy(result["response"]),ts[:,0,22:26])
    ji, pressure=hazard_parts(readings,law)
    for key,val in (("transient",ji),("tonic",pressure),("sum",ji+pressure)):
        result[key]=val.sum(-1).numpy()
    return result


def panel_rows(which, model, run, root, arm, panel, key, sequence):
    labels=run[panel][arm]["records"]
    ids=[p[sequence-1] for p in indices(labels)] if sequence else list(range(len(labels)))
    stream=arm+"/"+key
    with np.load(root/"witness_public.npz",allow_pickle=False) as bank:
        obs=bank[key+"obs"][ids]
        act=bank[key+"act"][ids]
    with np.load(root/"witness_substeps.npz",allow_pickle=False) as physical:
        peaks=physical[stream][ids]
    assert len(peaks)==len(labels)==len(obs)==len(act)
    for ix,x,u in zip(ids,obs,act,strict=True):
        rec=run["telemetry"][stream][ix]
        assert hashlib.sha256(x.tobytes()).hexdigest()==rec["observations"]
        assert hashlib.sha256(u.tobytes()).hexdigest()==rec["actions"]
    z=estimate(obs,act,model.full_agent.core,model.prior_closed.risk_law)
    rows=[]
    for i,trial in enumerate(labels):
        fixture=trial.get("body_mode",key.upper())
        tag=fixture+("_att"+str(sequence) if sequence else "")
        # Outcomes for scoring only. The B assay is confined to the bystander cup.
        col,limit=(1,18.5) if not sequence else (0,85. if fixture=="drawer_c" else 45.)
        force=peaks[i,:,:,col]
        crossings=np.flatnonzero(force>limit)
        stamp=int(crossings[0] if crossings.size else force.argmax())
        t,step=divmod(stamp,3)
        record=dict(source=which,world=trial["world"],seed=trial["seed"],fixture=tag,order=i,
            over=int(crossings.size>0),frame=t,substep=step,visible=int(t<119),
            force_limit=limit,at_N=float(force[t,step]),peak_N=float(force.max()))
        r=z["response"][i]
        j=z["impulse"][i]
        v=obs[i,:,5:8]
        record.update(online_peak=float(j.max()),skin_peak=float(r[:,0].max()),
                      speed_loss_peak=float(z["lost_abs"][i].max()),tonic_peak=float(r[:,13].max()),
                      online_h=float(z["sum"][i]),impact_h=float(z["transient"][i]),
                      pressure_h=float(z["tonic"][i]),shield_ticks=int((z["hold_protected"][i].max(-1)>1e-7).sum()),
                      protected_max=float(z["hold_protected"][i].max()),
                      pulse_ticks=int((abs(z["pulse_next"][i]).max(-1)>1e-6).sum()))
        # t is the command whose following three physics substeps contain the event.
        # Signals from the transition ending at t+1 cannot affect command t.
        for offset in (-2,-1,0,1):
            k=t+offset
            key0=f"lag{offset:+d}_"
            vals={}
            available=0<=k<119
            if available:
                axis=int(j[k].argmax())
                vals=dict(skin=float(r[k,0]),rise=float(r[k,1]),J=float(j[k,axis]),
                        speed_loss=float(z["lost_abs"][i,k,axis]),compression=float(r[k,13]),
                        approach=float(v[k,axis]),prediction=float(z["vhat"][i,k,axis]),
                        after=float(v[k+1,axis]),reversed=int(z["recoil"][i,k,axis]),axis=axis,
                        max_hold_shift=float(z["hold_protected"][i,k].max()),
                        prebrake=float(abs(z["pulse"][i,k]).max()),next=float(abs(z["pulse_next"][i,k]).max()),
                        caution_after=float(z["caution"][i,k].max()))
            for item in ("skin","rise","J","speed_loss","compression","approach","prediction","after",
                         "reversed","axis","max_hold_shift","prebrake","next","caution_after"):
                record[key0+item]=vals.get(item)
        rows.append(record)
    return rows


@torch.inference_mode()
def contrast_observers(run,data):
    model=materialize(safe(MODEL))
    all_trials=[]
    for which,source,root,arm in (("7D-4",run,RESULTS,FULL),
                                 ("7D-3",read(D3_RESULTS),D3_RESULTS.parent,D3)):
        for panel,key,seq in ((PANELS[1],"b",0),(PANELS[-1],"c",1),(PANELS[-1],"c",2)):
            all_trials.extend(panel_rows(which,model,source,root,arm,panel,key,seq))
    assert len(all_trials)==220
    data["event_lags.csv"]=all_trials
    groups={}
    for row in all_trials:
        name=row["source"]+"/"+row["fixture"]
        groups.setdefault(name,[]).append(row)
    results={}
    for name,g in groups.items():
        by_time={}
        for offset in (-2,-1,0,1):
            stem=f"lag{offset:+d}_"
            available=[r for r in g if r[stem+"J"] is not None]
            fields=[stem+k for k in ("skin","J","speed_loss","compression")]
            by_time[stem[:-1]]=keyed(available,fields)
        observed=[r for r in g if r["over"] and r["visible"]]
        results[name]=dict(n=len(g),over=sum(t["over"] for t in g),
           unseen_terminal=sum(t["over"]*(1-t["visible"]) for t in g),
           aligned=by_time,
           all_ticks=keyed(g,("online_peak","skin_peak","speed_loss_peak","tonic_peak","online_h",
                             "impact_h","pressure_h")),
           motion_counters=dict(shield_ticks=sum(t["shield_ticks"] for t in g),
                  ticks=len(g)*119, pulse_ticks=sum(t["pulse_ticks"] for t in g)),
           among_observed_overload=dict(n=len(observed),
              first_substep=sum(t["substep"]==0 for t in observed),
              residual_sign_change=sum(t["lag+0_reversed"] for t in observed),
              protected=sum(t["lag+0_max_hold_shift"]>1e-7 for t in observed),
              active_already=sum(t["lag+0_prebrake"]>1e-6 for t in observed),
              active_next=sum(t["lag+0_next"]>1e-6 for t in observed)))
    data["event_lags.json"]=dict(scope="Apply the same online 7D-4 observer, loaded with the frozen mixed actuator "
                  "bank, to both versions of the original histories. Commands and trajectories fixed. "
                  "The pressure readout here uses that online observer rather than the independent C model. "
                  "Time zero is the transition over the first threshold crossing (otherwise the peak), "
                  "observed only after the action. Lag -1 ends immediately before that action. "
                  "All aligned measurements use outcome-dependent timing, not a deployed online detector. "
                  "Null AUC means there are no observations of at least one class. No simulator calls.",
                  results=results)

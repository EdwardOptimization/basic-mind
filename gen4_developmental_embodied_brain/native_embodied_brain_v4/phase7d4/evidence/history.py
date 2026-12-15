"""Fixed-history policy interventions using ONLY archived motor and sensory data.

Every unmodified action is first required to agree byte for byte. The payload is a
post hoc readout. It cannot be loaded as a checkpoint or influence the simulator.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import numpy as np
import torch
from ..audit_results import read, canonical, OUT, PANELS, D2_RESULTS, D2
from ..collect import FULL, RESULTS as R
from ..transfer_diagnostics import servo_force
from ..checkpoint import safe, MODEL, materialize
from ..v4_7d4_brain_agent import local_offset, local_response, fast_zero


def indices(records):
    cursor=0
    for row in records:
        yield cursor,cursor+1
        cursor+=2+row["persistence_trials"]


def bounds(v):
    x = np.asarray(v, dtype=np.float64)
    return dict(n=x.size, mean=float(x.mean()), median=float(np.median(x)),
                p95=float(np.quantile(x,.95)), maximum=float(x.max())) if x.size else dict(n=0)


def ev_metrics(h, feature, base, touch, gate, damping, control, tasks):
    """Readout change at late t, conditioning on the same public inputs, fast state
    and static motor impedance. Neither population code nor feedback is re-fitted."""
    x = torch.from_numpy(np.array(feature))
    base = torch.from_numpy(np.array(base))
    access = torch.from_numpy(np.array(touch))
    gate = torch.from_numpy(np.array(gate))
    damping = torch.from_numpy(np.array(damping))
    c = torch.from_numpy(np.array(h))
    # Verify that the donor rows are immutable copies, including each final tick
    # immediately before the agent resets the recipient buffers in-place.
    assert torch.equal(x[...,45:93],control.event_readout(c,control.genome))
    def readout(y):
        slow = control.event_readout(y,control.genome)
        motor = torch.cat([x[...,:45],slow,x[...,93:]],-1)
        u = control.read_motor(motor, slow, access, base)
        return torch.tanh(u)*gate-damping
    def probe(interval):
        before = readout(c)
        shifted = c.roll(len(c)//2,0)
        prev = c.roll(40,1)
        # The time-shift view is used only at ages 40 and above.
        def impact(alt):
            changes = (readout(alt)-before).abs()[:,interval]
            return bounds(changes.numpy())
        def feature_swap(lo,hi,source):
            alt=c.clone()
            alt[...,lo:hi]=source[...,lo:hi]
            return impact(alt)
        return dict(zero=impact(c*0.),same_time_other=impact(shifted),
                    same_time_other_short=feature_swap(0,32,shifted),
                    same_time_other_events=feature_swap(32,48,shifted),
                    same_time_other_held=feature_swap(36,48,shifted),
                    within_trial_40_earlier=impact(prev),
                    events_40_earlier=feature_swap(32,48,prev),
                    events_zero=feature_swap(32,48,0.*c))
    result = dict(last40=probe(slice(80,120)), middle40=probe(slice(40,80)))
    latch = c[:,:,32:].numpy()
    assert (np.diff(latch[...,4:],axis=1)>=-1e-7).all()
    result["saturation_counts"] = {str(t): dict(
        peak=int((latch[:,t-1,4:8]>.99).sum()), release=int((latch[:,t-1,8:12]>.99).sum()),
        strike=int((latch[:,t-1,12:16]>.99).sum()), peak_sd=float(latch[:,t-1,4:8].std(0).mean()),
        release_sd=float(latch[:,t-1,8:12].std(0).mean())) for t in (40,80,120)}
    panels = {}
    for bank,values in zip(("current","peak","release","strike"),np.split(latch,4,axis=-1),strict=True):
        panels[bank]=dict(near_maximum_by_40=int((values[:,39]>.99).sum()),
                    near_maximum_by_80=int((values[:,79]>.99).sum()),
                    near_maximum_by_120=int((values[:,119]>.99).sum()), total=values[:,0,:].size,
                    last40_between_episode_std=values[:,80:].std(axis=0).mean(0).tolist(),
                    last40_mean=values[:,80:].mean(axis=(0,1)).tolist(),
                    first40_mean=values[:,:40].mean(axis=(0,1)).tolist())
    result["banks"]=panels
    # All ordered donor-recipient pairs. These switches live solely inside
    # the retained readout. Completion labels are used only for retrospective strata.
    factual=readout(c)
    acquired=np.array([int(w["latch_unlocked"]) for w in tasks])
    assert len(acquired)==len(c)
    assays={}
    for name,lo,hi in (("all",0,48),("events",32,48),("retained",36,48),("leaky",0,32)):
        magnitudes=[]
        different=[]
        for offset in range(1,len(c)):
            artificial=c.clone()
            artificial[...,lo:hi]=c.roll(offset,0)[...,lo:hi]
            delta=(readout(artificial)-factual).abs().numpy().astype(np.float64)
            magnitudes.extend(delta[:,80:120].mean((1,2)))
            different.extend(np.roll(acquired,offset)!=acquired)
        a,mask=np.array(magnitudes),np.array(different)
        assert len(mask)==870
        assays[name]=dict(all=bounds(a), same_unlock=bounds(a[~mask]), different_unlock=bounds(a[mask]))
    result["ordered_last40_swaps"]=assays
    return result


def force_effect(panel, observed, baseline, command):
    initial = servo_force(panel, observed, baseline)
    active = servo_force(panel, observed, command)
    delta = abs(active)-abs(initial)
    velocity=.5*observed[...,5:8]
    quasi = (abs(velocity)<.01) & (observed[..., [10,11,21]].max(-1,keepdims=True)>.53)
    power = velocity*(active-initial)
    return dict(n=delta.size, larger=int((delta>.1).sum()), smaller=int((delta<-.1).sum()),
        with_more_power=int(((delta>.1)&(power>.001)).sum()),
        with_less_power=int(((delta>.1)&(power<-.001)).sum()),
        aggregate_positive_power_W=float(power[power>.001].sum()),
        aggregate_negative_power_W=float(power[power<-.001].sum()),
        quasistatic=int(quasi.sum()), quasi_larger=int((quasi&(delta>.1)).sum()),
        quasi_smaller=int((quasi&(delta<-.1)).sum()), signed_force_delta=bounds(delta),
        change_over_quarter_N=int((delta>.25).sum()))


def events(substeps, label, world):
    bounds = (("glass",1,18.5),)
    if label=="a":
        # The original fixture uses 18.5 N for fragile targets, 65 N for heavy ones.
        # Only this external post-run audit reads identities; no labels reach the agent.
        assert world.endswith(("_frag","_heavy"))
        bounds+= (("robot18",0,18.5),) if world.endswith("_frag") else (("robot65",0,65.),)
    if label=="b":
        bounds+= (("robot85",0,85.),)
    if label=="peg_c":
        bounds+= (("robot45",0,45.),)
    if label=="drawer_c":
        bounds+= (("robot85",0,85.),)
    v=[]
    for cause,index,limit in bounds:
        values=substeps[...,index]
        exceeds=np.flatnonzero(values>limit)
        if len(exceeds):
            f=int(exceeds[0])
            v.append(dict(cause=cause,frame=f//3,substep=f%3,first_N=float(values.flat[f]),max_N=float(values.max())))
    return sorted(v,key=lambda y:(y["frame"],y["substep"]))


@torch.inference_mode()
def study():
    torch.set_num_threads(16)
    agent=materialize(safe(MODEL)).full_agent
    run = read(OUT)
    with np.load(R/"witness_public.npz") as bank, np.load(R/"witness_substeps.npz") as physics:
        findings = {}
        critical = []
        channels,feedback,guard_state = [],[],{}
        held = {}
        arm = agent.core
        response=arm.response.numpy()
        cuts={k:physics[k] for k in physics.files if k.startswith(("no_prebrake_","no_impulse_"))}
        for panel,key in zip(PANELS,"abc",strict=True):
            records=run[panel][FULL]["records"]
            obs=bank[key+"obs"]
            issued=bank[key+"act"]
            stream=FULL+"/"+key
            loads=physics[stream]
            expected=run["telemetry"][stream]
            assert len(expected)==len(issued)==len(obs)==len(loads)
            for x,u,receipt in zip(obs,issued,expected,strict=True):
                assert hashlib.sha256(x.tobytes()).hexdigest()==receipt["observations"]
                assert hashlib.sha256(u.tobytes()).hexdigest()==receipt["actions"]
            all_frames={}
            for i,record in enumerate(records):
                blocks=enumerate(list(indices(records))[i],1) if key=="c" else [(0,i)]
                for attempt,ix in blocks:
                    group=key if not attempt else record["body_mode"]+"_att"+str(attempt)
                    history=all_frames.setdefault(group,[])
                    x,u=obs[ix],issued[ix]
                    label=record.get("body_mode",key)
                    theta=np.zeros(12,np.float32) if attempt!=2 else run["planning_telemetry"][FULL][i]["best_params"]
                    agent.sleep_consolidate(theta)
                    raw=fast_zero()
                    cutkin=fast_zero()
                    seen=[]
                    local=[]
                    for t,frame in enumerate(x):
                        stimulus=torch.from_numpy(frame[:26])
                        before=agent.s_latch
                        actual=agent.act(frame)
                        assert np.array_equal(actual,u[t]),(stream,ix,t)
                        core=agent.core
                        hf=agent.h_fast
                        hs=core.event_readout(agent.h_slow,core.genome)
                        aff=core.affinity(stimulus)
                        features=core.motor_features(stimulus,hf,hs)
                        base=core.infant(stimulus,hf)
                        logits=core.read_motor(features,hs,aff,base)
                        tact=stimulus[10:22]
                        gate=core.motor_guard(tact,torch.zeros(1))
                        impedance=(aff@core.admittance)*stimulus[5:8]
                        drag=torch.cat((impedance,torch.zeros(1)))
                        y=torch.tanh(logits)*gate-drag
                        from ..v4_7d4_brain_agent import modulate
                        g=core.spinal(tact,.20 * agent.theta_reflex[11:12]).unsqueeze(-1)
                        source=modulate(stimulus[:10],tact,before,agent.theta_reflex,y,g)[0].numpy()
                        if key=="b":
                            local.append((agent.h_slow.numpy().copy(),features.numpy(),base.numpy(),aff.numpy(),gate.numpy(),drag.numpy()))
                        def calculate(pre=1.,ref=1.,state=None):
                            state=agent.local_state() if state is None else state
                            return np.clip(source+local_offset(source,frame, hf.numpy(), state, ref,core.g,pre),-1.,1.)
                        assert np.array_equal(calculate(), actual),(stream, ix, t)
                        passive=calculate(0.)
                        raw_cmd=calculate(ref=0.,state=raw)
                        skin=calculate(state=cutkin)
                        # Keep *the actual preceding total commands* in both counterfactual states.
                        seen.append(dict(actual=actual, uncorrected=source.clip(-1.,1.), passive=passive, raw=raw_cmd, no_impulse=skin,
                              sense=frame[:22], previous=agent.u_hold.copy(), unshielded=cutkin[2].copy(), pulse=agent.pulse.copy(),
                              caution=agent.caution.copy(), gap=source-agent.u_hold, effort=actual-agent.u_hold))
                        if t<119:
                            raw=local_response(frame,actual,x[t+1],hf.numpy(),raw,response,1.,.88,0.,core.g)
                            cutkin=local_response(frame,actual,x[t+1],hf.numpy(),cutkin,response,1.,.88,1.,core.g,impulse_on=0.)
                            agent.on_step_feedback(frame,actual,x[t+1])
                    history.append(seen)
                    if local:
                        held[i]=local
                    cut_group="no_prebrake_"+key+("_attempt"+str(attempt) if attempt else "")
                    cut = cuts[cut_group][i]
                    actual_force=loads[ix]
                    differences=np.max(abs(np.asarray([r["actual"]-r["passive"] for r in seen])),axis=-1)
                    onset=np.flatnonzero(differences>0)
                    material=np.flatnonzero(differences>1e-7)
                    output_diff=np.flatnonzero((cut!=actual_force).any(axis=(1,2)))
                    factual=expected[ix]
                    control=run["mechanism_controls"]["telemetry"][cut_group][i]
                    if not len(onset):
                        assert not len(output_diff) and factual["actions"]==control["actions"]
                    if len(output_diff):
                        assert len(onset) and output_diff[0]>=onset[0]
                    side=1 if key in ("a","b") else 0
                    limit=18.5 if side else (85. if label=="drawer_c" else 45.)
                    def measured(force):
                        surface=force[:,:,side]
                        stamp=np.flatnonzero(surface>limit)
                        return dict(max_N=float(surface.max()),
                                  first_N=float(surface.flat[stamp[0]]) if len(stamp) else None,
                                  first_t=int(stamp[0]//3) if len(stamp) else None,
                                  first_substep=int(stamp[0]%3) if len(stamp) else None)
                    def start(stamps):return int(stamps[0]) if len(stamps) else None
                    channels.append(dict(group=group,world=record["world"],seed=record["seed"],
                                  impulse= start(onset), material= start(material), force_change=start(output_diff),
                                  identical_actions=factual["actions"]==control["actions"],
                                  active_steps=int(len(material)),strongest=float(differences.max()),
                                  actual=measured(actual_force),cut=measured(cut)))
                    # Before the first command difference, sensor histories on
                    # the two deterministic executions are identical. Later
                    # command deltas here are fixed-history interventions only.
                    ablate="no_impulse_"+key+("_attempt"+str(attempt) if attempt else "")
                    knockout=cuts[ablate][i]
                    alt=run["mechanism_controls"]["telemetry"][ablate][i]
                    knocks=np.max(abs(np.asarray([r["actual"]-r["no_impulse"] for r in seen])),axis=-1)
                    change=np.flatnonzero(knocks>0)
                    difference=np.flatnonzero((knockout!=actual_force).any(axis=(1,2)))
                    if not len(change):
                        assert not len(difference) and factual["actions"]==alt["actions"]
                    if len(difference):
                        assert len(change) and difference[0]>=change[0]
                    lt=events(knockout,label,record["world"])
                    rt=events(actual_force,label,record["world"])
                    factual_key="att"+str(attempt)+"_" if attempt else ""
                    other=run["mechanism_controls"]["results"][ablate]["records"][i]
                    assert other["world"]==record["world"] and bool(lt)==other["damaged"]
                    feedback.append(dict(group=group,world=record["world"],seed=record["seed"],
                        initial_command_split=start(change),material_split=start(np.flatnonzero(knocks>1e-7)),
                        initial_force_split=start(difference),identical_actions=factual["actions"]==alt["actions"],
                        conditioned_max_difference=float(knocks.max()),full_peak=measured(actual_force),
                        cut_peak=measured(knockout),full_injury=rt,cut_injury=lt,
                        full_pass=record[factual_key+"success"],cut_pass=other["success"]))
                    # First true threshold excursion, including forces *within* a controller period.
                    injury=events(loads[ix],label,record["world"])
                    result_key="att"+str(attempt)+"_damaged" if attempt else "damaged"
                    assert bool(injury)==record[result_key], (stream,ix,injury,record[result_key])
                    if injury:
                        p=injury[0]["frame"]
                        context=[]
                        for j in range(max(p-5,0),p+1):
                            frame=seen[j]
                            v=frame["sense"]
                            point = dict(t=j, pre_signal=float(v[[10,11,21]].max()),
                                 velocity=v[5:8].tolist(), peak_robot_N=float(loads[ix,j,:,0].max()),
                                 peak_glass_N=float(loads[ix,j,:,1].max()),
                                 antagonist=(frame["actual"]-frame["passive"]).tolist())
                            point.update({k:frame[k].tolist() for k in
                                ("uncorrected","passive","actual","previous","pulse","caution")})
                            context.append(point)
                        critical.append(dict(group=group,seed=record["seed"],world=record["world"],
                                             thresholds=injury,preceding=context))
            for group, histories in all_frames.items():
                def series(name):
                    return np.asarray([[step[name] for step in ep] for ep in histories])
                x,applied,uncorrected,off,rawstate,hold=map(series,
                      ("sense","actual","uncorrected","passive","raw","previous"))
                active=applied-off
                changed=abs(active[...,:3])>1e-7
                velocities=x[...,5:8]
                swap=((off[...,:3]-hold[...,:3]) * velocities>0) & ((applied[...,:3]-hold[...,:3])*velocities<0)
                # After a bounce, motion can be *away* from the direction that
                # was resisted. Audit this separately rather than force it to zero.
                assert not ((active[...,:3]*series("pulse")[...,:3])>1e-7).any()
                returning=int(((active[...,:3]*velocities)>1e-7).sum())
                summary=dict(returning_axes=returning,kin_changed=int((abs(applied-series("no_impulse"))>1e-7).any(-1).sum()),record_count=len(histories),ticks=len(histories)*120,prebrake_axes=int(changed.sum()),
                     prebrake_ticks=int(changed.any(-1).sum()), across_hold=int((swap&changed).sum()),
                     caution_count=int((series("caution")[...,:3]>.001).sum()),
                     active_deltas=bounds(abs(active[...,:3][changed])), peak_caution=float(series("caution").max()))
                if key!="c":
                    for title,aa,bb in (("full",uncorrected,applied),("static_only",uncorrected,off),
                                        ("active_increment",off,applied),("impulse_increment",series("no_impulse"),applied),("raw_reference",uncorrected,rawstate)):
                        summary[title]=force_effect(key,x,aa,bb)
                # Anatomical references are audit-only. After 5 commands,
                # compute the positional force-neutral u (before damping).
                ideal=np.zeros_like(x[..., :3],dtype=np.float64)
                if key!="c":
                    shift=[0.,0.,.018] if key=="a" else [-.04,0.,.028]
                    scale=[.18,.18,.102] if key=="a" else [.14,.18,.052]
                    ideal=(x[...,:3]*np.asarray([.2,.2,.16])-shift)/scale
                u_error=abs(hold[...,:3]-ideal)[:,5:]
                unprotected=abs(series("unshielded")[...,:3]-ideal)[:,5:]
                guard_state[group]=dict(n=u_error.size,protected=bounds(u_error),cut=bounds(unprotected),
                       closer_axis_ticks=int((u_error<unprotected-1e-7).sum()),
                       farther_axis_ticks=int((u_error>unprotected+1e-7).sum()))
                findings[group]=summary
        assert sum(v["ticks"] for v in findings.values())==140*120
        assert len(held)==30
        sensory=[np.asarray(v) for v in zip(*(list(zip(*u,strict=True)) for u in held.values()),strict=True)]
        slow=ev_metrics(*sensory,arm,run[PANELS[1]][FULL]["records"])
        return dict(public_commands_verified=16800, new_physics_calls=0,
             definition="Same observed histories. Only the outgoing command at the indexed tick is changed. No physical contact scores are inferred from the altered readout. Event swaps hold fast and guard inputs fixed, before local offsets.",
             streams=findings, slow_assay=slow,events=critical,brake_pairs=channels,
             impulse_pairs=feedback,hold_shield=guard_state)


def check(write=False):
    report=study()
    path=R/"damage_readout.json"
    encoded=json.dumps(report,indent=2,allow_nan=False)
    if write:
        path.write_text(encoded+"\n")
    assert canonical(report)==canonical(read(path))
    print("History confirmed",report["public_commands_verified"])


if __name__=="__main__":
    cfg=argparse.ArgumentParser()
    cfg.add_argument("--write",action="store_true")
    check(cfg.parse_args().write)

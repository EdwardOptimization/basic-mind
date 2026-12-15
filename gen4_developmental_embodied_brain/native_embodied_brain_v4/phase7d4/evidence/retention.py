"""Same-age public replay and post hoc motor readout swaps at three registered ages."""
import hashlib
import numpy as np
import torch

from native_embodied_brain_v4.phase7d3 import checkpoint as prev
from .. import checkpoint as locked
from ..collect import FULL, RESULTS
from ..audit_results import D3, D3_RESULTS, PANELS, read


@torch.inference_mode()
def age_report(version,agent,arm,folder,run):
    stream=arm+"/b"
    records=run[PANELS[1]][arm]["records"]
    with np.load(folder/"witness_public.npz",allow_pickle=False) as bank:
        x,u=bank["bobs"],bank["bact"]
    assert len(x)==len(u)==30
    core=agent.core
    samples=[]
    barriers=[]
    for obs,commands,tag in zip(x,u,run["telemetry"][stream],strict=True):
        assert hashlib.sha256(obs.tobytes()).hexdigest()==tag["observations"]
        assert hashlib.sha256(commands.tobytes()).hexdigest()==tag["actions"]
        agent.sleep_consolidate(np.zeros(12,np.float32))
        trial=[]
        latch_path=[]
        for t,frame in enumerate(obs):
            emitted=agent.act(frame)
            np.testing.assert_array_equal(emitted,commands[t])
            latch_path.append(agent.h_slow[36:].clone())
            if t+1 in (40,80,120):
                public=torch.from_numpy(frame[:26])
                aff=core.affinity(public)
                base=core.infant(public,agent.h_fast)
                slow=core.event_readout(agent.h_slow,core.genome)
                feat=core.motor_features(public,agent.h_fast,slow)
                gate=core.motor_guard(public[10:22],torch.zeros(1))
                trial.append([v.clone() for v in (agent.h_slow,feat,aff,base,gate)])
            if t+1<len(obs):
                agent.on_step_feedback(frame,emitted,obs[t+1])
        barriers.append(torch.stack(latch_path))
        samples.append([torch.stack(x) for x in zip(*trial,strict=True)])
    h,feat,aff,base,gate=[torch.stack(x) for x in zip(*samples,strict=True)]
    def readout(s):
        # The fixed additive velocity term cancels for each recipient.
        event=core.event_readout(s,core.genome)
        motor=torch.cat((feat[...,:45],event,feat[...,93:]),-1)
        return core.read_motor(motor,event,aff,base).tanh()*gate
    factual=readout(h)
    outcomes=np.array([r["latch_unlocked"] for r in records],bool)
    ledger=[]
    for region,start,end in (("whole",0,48),("short",0,32),("events",32,48),("retained",36,48)):
        combined=[]
        mask=[]
        for shift in range(1,len(h)):
            swap=h.clone()
            swap[...,start:end]=h.roll(shift,0)[...,start:end]
            combined.append((readout(swap)-factual).abs().mean(-1).numpy())
            mask.append(outcomes!=np.roll(outcomes,shift))
        delta=np.concatenate(combined).astype(float)
        split=np.concatenate(mask)
        assert len(delta)==870
        for j,t in enumerate((40,80,120)):
            ledger.append(dict(phase=version,age=t,scope=region,total_pairs=len(delta),
                     equal=int((~split).sum()),different=int(split.sum()),
                     mean_abs=float(delta[:,j].mean()),same_unlock=float(delta[~split,j].mean()),
                     different_unlock=float(delta[split,j].mean())))
    retained=torch.stack(barriers)
    if version=='7D-4':
        # The numeric ceiling (.99) and closed write gate are distinct.
        closed=(1.-3.*retained).relu()==0
        assert torch.equal(retained[:,1:][closed[:,:-1]], retained[:,:-1][closed[:,:-1]])
    profiles=[]
    for j,t in enumerate((40,80,120)):
        for k,name in enumerate(("afferent","peak","release","strike")):
            val=h[:,j,32+4*k:36+4*k].numpy()
            profiles.append(dict(phase=version,age=t,bank=name,channels=val.size,
                       saturation=int((val>.99).sum()),zeros=int((val==0.).sum()),
                       refractory_locked=int(closed[:,t-1,4*k-4:4*k].sum()) if version=='7D-4' and k else None,
                       mean=float(val.mean()),mean_between_sd=float(val.std(axis=0).mean()),
                       direction0=float(val[:,0].mean()),direction1=float(val[:,1].mean()),
                       direction2=float(val[:,2].mean()),direction3=float(val[:,3].mean())))
    return profiles,ledger


def retain(run,data):
    threads=torch.get_num_threads()
    try:
        torch.set_num_threads(16)
        m=prev.materialize(prev.safe(prev.MODEL))
        pa,la=age_report("7D-3",m.full_agent,D3,D3_RESULTS.parent,read(D3_RESULTS))
        reference=read(D3_RESULTS.parent/"damage_readout.json")["slow_assay"]["banks"]
        for row in pa:
            if row["bank"]!="afferent":
                assert row["saturation"]==reference[row["bank"]]["near_maximum_by_"+str(row["age"])]
        n=locked.materialize(locked.safe(locked.MODEL))
        pb,lb=age_report("7D-4",n.full_agent,FULL,RESULTS,run)
        data["event_occupancy.csv"]=pa+pb
        data["same_age_swaps.csv"]=la+lb
    finally:
        torch.set_num_threads(threads)

"""Read-only attribution of the development budget, inherited alleles and frozen parameters."""
from __future__ import annotations
import numpy as np
import torch
import json
import itertools
from ..collect import CACHE, FULL, FLAT, UNC, VLA, RESULTS, sha
from ..checkpoint import safe, MODEL, DAY, NATIVE
from ..audit_results import read,D3_RESULTS,OUT,PANELS
from ..genome import LOCI, decode, ZERO


def evolution(data):
    base = RESULTS/"meta"
    audit = read(base/"evolution.json")
    storage = np.load(base/"final/tournament.npz", allow_pickle=False)
    winner = int(storage["chosen"])
    assert winner - 1 == audit["winner_lineage"]
    scores = storage["returns"]
    assert scores.shape == (16,13,5)
    pair = scores[:,winner,:]-scores[:,0,:]
    differences = pair[:,:4].mean(-1)
    rollout = audit["model_transition_steps"]
    assert rollout == 12*(31*2+6)*32*(4*6+6)*5*120
    candidates = [np.load(base/("local" if k<6 else "cloud")/f"line{k:02d}.npz",allow_pickle=False)
                  for k in range(12)]
    training_table, inherited=[],[]
    for k,runner in enumerate(candidates):
        for g,seq in enumerate(runner["population"]):
            scores_g = runner["fitness"][g]
            vals=runner["returns"][g]
            best=int(np.argmax(scores_g))
            row = dict(lineage=k,generation=g,ancestry_rank=best,generation_mean=float(scores_g.mean()/10000),
                        winner_return=float(scores_g.max()/10000),
                        unique_programs=len(set(t.tobytes() for t in seq)))
            row.update({name:float(value) for name,value in zip(
                ("infant","A","B","C","diagnostic_replacement_rate"), vals[best], strict=True)})
            training_table.append(row)
        assert np.array_equal(storage["codes"][k+1],runner["champion"])
    for i,(name,baseline,radius) in enumerate(LOCI):
        founders = np.concatenate([p["population"][0,:,i] for p in candidates])
        final = np.array([p["champion"][i] for p in candidates])
        inherited.append(dict(name=name, g0=baseline, radius=radius, allele=int(storage["codes"][winner,i]),
                             expressed=audit["decoded"][i], parent_allele_mean=float(founders.mean()),
                             champion_allele_mean=float(final.mean()), champion_allele_sd=float(final.std()),
                             higher=int((final>0).sum()), lower=int((final<0).sum())))
    data["meta_by_generation.csv"] = training_table
    data["meta_alleles.csv"] = inherited
    # This is the tournament used to select the program and is not an inferential test.
    data["meta_validation.json"] = dict(
        domain="training only. Common 16 validation draws, used for selection. Endpoints and model channels can repeat.",
        source=sha(base/"final/tournament.npz"), finalist_index=winner,
        order=["infant","A","B","C","diagnostic_replacement_rate"],
        returns_G0=scores[:,0,:].mean(0).tolist(), returns_winner=scores[:,winner,:].mean(0).tolist(),
        marginal_deltas=pair.mean(0).tolist(), combined_gain=float(differences.mean()),
        draws_positive=int((differences>0).sum()), all_gains=differences.tolist(),
        tied_lineages=(np.flatnonzero(storage["fitness"][1:]==storage["fitness"][winner])).tolist(),
        population_steps=rollout, unique_lineage_generation_slots=12*32*32,
        total_slots_with_overlap=14*32*32,
        measured_weight_agreement=audit["common"],
        aggregate_measure="Bounded influence around each candidate panel median, with a 20% worst-delta penalty.",
        selection_points=storage["fitness"].tolist(),
        winner_gain=int(storage["fitness"][winner]-storage["fitness"][0]))
    for p in candidates: p.close()
    storage.close()


def development_boundary(data):
    # Same recipient assay across versions. The zero genome controls the
    # *deployment* after a common offline training, never an independent retraining.
    frozen = safe(MODEL)
    predecessor = safe(D3_RESULTS.parent/"v4_7d3_models.pt")
    day,prior=frozen["day1_ungrown"],predecessor["day1_ungrown"]
    body = day["core"]
    core = ("aim.","hand.","predict.","mlp_gate.","spinal_guard.","plant","guard_axis_logits")
    kept = [k for k in body if k.startswith(core)]
    assert kept
    audit={}
    for arm in (*DAY,"full","flat"):
        tables = frozen[arm]["core"]
        diff = [k for k in kept if not torch.equal(tables[k],body[k])]
        assert not diff
        audit[arm]=len(kept)
    # The original weights and inference calibration remain publicly auditable.
    trained=[]
    for name,fold in zip(NATIVE, (FULL,FLAT,UNC),strict=True):
        stored = safe(CACHE/fold/"learner.pt")["agent"]
        x,y=stored["core"],frozen[name]["core"]
        assert x.keys()==y.keys()
        assert all(torch.equal(x[k],y[k]) for k in x if k != "genome")
        assert torch.equal(x["genome"],torch.from_numpy(decode(ZERO)))
        assert all(torch.equal(t,frozen[name]["vision"][k]) for k,t in stored["vision"].items())
        trained.append(dict(recipient=name,core_tensors_unchanged=len(x)-1,
                            vision_tensors_unchanged=len(stored["vision"]),
                            genomic_state_tensors_changed=int(not torch.equal(x["genome"],y["genome"]))))
    run=read(OUT)
    paired=[]
    for stage,pre,post in (("A",FULL+"/a","infant_on_a"),("infant",DAY[0],"adult_infant")):
        old=run["raw_transcripts"][pre]["real"]
        new=run["mechanism_controls"]["raw_transcripts"][post]["real"]
        assert len(old)==len(new)==30
        for ix,(x,y) in enumerate(zip(old,new,strict=True)):
            assert x==y
            paired.append(dict(assay=stage,index=ix,baseline=x,recipient=y))
    changed = [k for k in kept if not torch.equal(body[k],prior["core"][k])]
    data["no_forgetting.csv"]=paired
    data["tissue.json"]=dict(protected_groups=kept, counts=audit,
                    cross_version_changes=changed, within_stage_missing=0, evidence=trained,
                    cross_version_vision_changes=[k for k,v in day["vision"].items()
                                                 if not torch.equal(v,prior["vision"][k])],
                    preserved_trajectories=sum(q["baseline"]==q["recipient"] for q in paired))
    terms=[]
    for d, label in ((predecessor,"7D-3"),(frozen,"7D-4")):
        for name in NATIVE:
            dev=d["train_stats"][name]
            cells = dev["relay_final"]
            terms.append(dict(version=label, arm=name,
                     matches=dev["infant_hash_at_end_stage1"]==dev["infant_hash_at_end_stage2"],
                     high_Inf=dev["high_rew_Inf"], high_A=dev["high_rew_A"], high_B=dev["high_rew_B"],
                     support=cells["effective_support"], average_phase_change=cells["phase_shift_abs"],
                     rmse=cells["rmse_elite"], rmse_last_third=cells["rmse_thirds"][-1],
                     onpolicy=cells["rmse_onpolicy"]))
    data["stage2_training.csv"]=terms

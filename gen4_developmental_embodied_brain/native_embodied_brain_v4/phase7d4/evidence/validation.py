"""Post-freeze receipt and conditional-rank checks. No model fitting and no simulator."""
import json

import numpy as np

from ..checkpoint import safe
from ..collect import CACHE, FULL, RESULTS as R, sha


def pairs(positive, risk):
    # Comparable pairs only. Treat exact ties as half a win.
    p, q = risk[positive], risk[~positive]
    return (int(2*(p[:,None] > q).sum() + (p[:,None] == q).sum()), len(p)*len(q))


def within(group, truth, value):
    numer, denom = pairs(truth, value)
    compared = [pairs(truth[group==i],value[group==i]) for i in np.unique(group)]
    wnum, wden = map(sum,zip(*compared))
    return dict(n=len(group),n_positive=int(truth.sum()),pairs=denom,
                auc=numer/(2*denom) if denom else None,
                groups=len(compared), informative_groups=sum(b!=0 for a,b in compared),
                within_pairs=wden,within_auc=wnum/(2*wden) if wden else None,
                group_macro_auc=float(np.mean([a/(2*b) for a,b in compared if b])) if wden else None)


def check_batches(data):
    root = CACHE / "shared"
    pack = safe(root / "contacts.pt")
    assert sorted(pack)==sorted(("agent_sha256","design","ledger","source_receipts","x","u"))
    assert sha(CACHE/FULL/"learner.pt")==pack["agent_sha256"]
    x, u = pack["x"].numpy(),pack["u"].numpy()
    assert (x.shape,u.shape)==((40,34,120,42),(40,34,120,4))
    dev=json.loads((R/"dream_development.json").read_text())
    lock=json.loads((R/"validation_lock.json").read_text())
    first=json.loads((R/"prototypes/initial_check/dream_development.json").read_text())
    series={k:np.asarray(v) for k,v in dev["data"].items()}
    for key in ("public","group","family","row"):
        np.testing.assert_array_equal(series[key],first["data"][key])
    assert lock["calibration_n"]==1122 and lock["training_only_refit_bit_exact"]
    series["selected"]=np.asarray(lock["predictions"])
    receipts=[]
    with np.load(root/"probe.npz",allow_pickle=False) as source:
        np.testing.assert_array_equal(x[:,33,:,:26],source["obs"][:,:,:26])
        np.testing.assert_array_equal(u[:,33],source["act"])
    for i in range(40):
        d = root/"contact"/f"{i:02d}"
        seal=json.loads((d/"seal.json").read_text())
        assert seal["index"]==i and seal["training_model"]==pack["agent_sha256"]
        assert sha(d/"seal.json")==pack["source_receipts"][i]
        assert sha(d/"sensory.npz")==seal["data"] and sha(d/"public_return.npy")==seal["returns"]
        with np.load(d/"sensory.npz",allow_pickle=False) as raw:
            assert sorted(raw.files)==["actions","obs","params"]
            np.testing.assert_array_equal(x[i,:33,:,:26],raw["obs"][:,:,:26])
            np.testing.assert_array_equal(u[i,:33],raw["actions"])
            np.testing.assert_array_equal(pack["design"][i].numpy(),raw["params"][1:])
        scalar=np.load(d/"public_return.npy",allow_pickle=False)
        assert scalar.shape==(33,) and np.isfinite(scalar).all()
        if i>=34:
            np.testing.assert_array_equal(series["public"][series["group"]==i],scalar)
        receipts.append(dict(group=i,split="fit" if i<34 else "development_check",
                             exposures=seal["ledger"]["suite_c_wm_pretrain_episodes"],shared_probe=1,
                             receipts_sha256=pack["source_receipts"][i],scalar_sha256=seal["returns"],
                             sensory_sha256=seal["data"]))
    assert len(set(row["receipts_sha256"] for row in receipts))==40
    assert sum(row["exposures"]+row["shared_probe"] for row in receipts)==1360
    assert pack["ledger"]["suite_c_wm_pretrain_steps"]==163200
    data["development_receipts.csv"]=receipts
    line=series["row"]<17
    flag=series["family"]
    out=[]
    for name,mask in (("all",line|~line),("closed",line),("open",~line),
                      ("drawer",flag),("peg",~flag),("drawer_closed",flag & line),
                      ("drawer_open",flag & ~line),("peg_closed",~flag & line),("peg_open",~flag & ~line)):
        for target,col in (("severe",series["public"] < -1.),("deficit",series["deficit"] > .5)):
            for key in ("skin","impact","pressure","measured","given_actions","closed_dream","selected"):
                base=within(series["group"][mask],col[mask],series[key][mask])
                origin=dev if key!="selected" else lock
                orig_key=key if key!="selected" else "closed_dream"
                assert base["auc"]==origin["conditional"][name][orig_key][target+"_auc"]
                out.append(dict(panel=name,reference=target,readout=key,**base))
    data["development_stratified.csv"]=out
    data["development_groups.csv"]=[
        dict(group=i,source="drawer" if flag[a][0] else "peg",
             policy="closed" if closed else "open",count=int(a.sum()),
             severe=int((series["public"][a]<-1).sum()),
             deficit=int((series["deficit"][a]>.5).sum()),
             **{k:within(series["group"][a],series["public"][a]<-1,series[k][a])["auc"]
                for k in ("impact","pressure","measured","given_actions","closed_dream","selected")})
        for i in range(34,40) for closed in (True,False)
        for a in [(series["group"]==i)&(line==closed)]]

def development_trail(data):
    """Cross-check intermediate rows at the exact checkpoint they describe."""
    from pathlib import Path
    import hashlib
    old=R/"prototypes/initial_check"
    code=Path(__file__).resolve().parents[1]
    rows=[]
    for file in ("forecast","initial_check","validation_final"):
        for line in (R/("logs/"+file+".sha256")).read_text().splitlines():
            saved,full=line.split(maxsplit=1)
            name=Path(full).name
            artifact=name
            if file=="initial_check" or (file=="forecast" and name=="wm.pt"):
                path=old/name
            elif file=="forecast":
                path=R/name
            elif name=="wm.pt":
                path=CACHE/"shared"/name
            else:
                path=code/name
            buf=path.read_bytes()
            note="byte match"
            if file=="validation_final" and name=="interoception.py":
                buf=buf.replace(b"anchors",b"out")
                note="reconstructed from final by restoring the old local variable spelling"
            assert hashlib.sha256(buf).hexdigest()==saved,(file,name)
            rows.append(dict(snapshot=file,artifact=artifact, archived=str(path.relative_to(R.parents[2])),
                             digest_at_development=saved, sha256_at_seal=sha(path), method=note))
    for name,model in (("prototypes/vfit.json",R/"prototypes/forecast_v1.pt"),
                       ("prototypes/vfit2.json",old/"wm.pt"),
                       ("prototypes/initial_check/dream_development.json",old/"wm.pt"),
                       ("prototypes/final_fitting.json",CACHE/"shared/wm.pt"),
                       ("dream_development.json",CACHE/"shared/wm.pt")):
        doc=json.loads((R/name).read_text())
        assert doc["model_sha"]==sha(model)
        assert not doc["physics_calls"]
        assert doc['validation_groups']==(list(range(34)) if doc["fitted_only"] else list(range(34,40)))
    data["development_timeline.csv"]=rows

def substrate(data):
    """Rebuild the pre-selection tensor substrate without the six validation groups."""
    import torch
    from ..meta_export import INPUT, sample_c, group, SEED
    from ..v4_7d4_trainer import unpack_brain
    from ..collect import FLAT, UNC
    info=json.loads((INPUT/"exposures.json").read_text())
    dataset=safe(INPUT/"policy_and_dynamics.pt")
    assert sorted(dataset)==["c","core","windows"]
    model=safe(CACHE/"shared/wm.pt")
    agent=safe(CACHE/FULL/"learner.pt")["agent"]
    assert agent["core"].keys()==dataset["core"].keys()
    assert all(torch.equal(v,dataset["core"][k]) for k,v in agent["core"].items())
    actual=safe(CACHE/"shared/contacts.pt")
    truncated={k:actual[k][:34,:1] for k in ("x","u")}
    assert info["proposal_contexts"]==len(dataset["c"]["ctx"])==34
    with torch.inference_mode():
        derived=sample_c(model,truncated)
        assert derived.keys()==dataset["c"].keys()
        diffs={k:float((x-dataset["c"][k]).abs().max()) for k,x in derived.items()}
        assert max(diffs.values())==0.
        assert torch.equal(dataset["c"]["risk_law"],model["prior_open"]["risk_law"])
        recipient=unpack_brain(agent)
        exact={}
        for i,name in enumerate(("infant","multi","relay")):
            src=CACHE/FULL/(name+".npz")
            assert all(sha(CACHE/k/src.name)==sha(src) for k in (FLAT,UNC))
            estimates,receipt=group(recipient,CACHE/FULL,SEED+12000+i,name)
            assert receipt["anchors"]==info[name]["anchors"]
            errors=[float((item-file[i]).abs().max()) for item,file in zip(estimates,dataset["windows"],strict=True)]
            exact[name]=dict(anchor_count=len(receipt["anchors"]),retained=receipt["retained"],max_abs=errors)
            assert max(errors)<1e-5
    data["meta_source_audit.json"]=dict(
        source=sha(INPUT/"policy_and_dynamics.pt"), common_discovery=exact,
        core_tensors=len(agent["core"]), fixed_contexts=len(dataset["c"]["ctx"]),
        recomputed_without_six_groups=diffs, same_law=True,
        scope="Recreate all C activation, projection, prior and response tensors from the locked sensory model "
             "and only row 0 of groups 0..33. Recreate three training tubes from the common retained demonstrations. "
             "Not a replay of GPU training or a claim of an independent validation population.")

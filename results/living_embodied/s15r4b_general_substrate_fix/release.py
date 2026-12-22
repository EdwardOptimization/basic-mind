"""Run after all four champions have been tested. No access to stage 2 here."""
import runtime
from pathlib import Path
import json, numpy as np
from pipeline import check, seal, loadgenes, digest, panel, arms

def validate():
    check("sources","initial","training","native","frozen")
    assert not Path("raw/hex12.xml").exists()
    docs=[json.loads(Path("raw/"+k+".json").read_text()) for k in ("pre","champion")]
    pre,champ=docs
    assert not pre["champions"] and champ["champions"]
    assert champ["fixtures"]==pre["fixtures"] and champ["white"]==pre["white"]
    assert list(champ["arms"])==arms[:4]
    for name,v in champ["arms"].items():
        assert v["permutations"]==48 and v["perm_error"]<1e-12 and v["parity"]<1e-4
        assert v["odd_trials"]==100000 and v["zero"]==v["odd"]==v["y0"]==0
        assert v["scale"]==pre["arms"][name]["scale"]
        if name in "BD":
            assert len(v["scale"])==12 and max(v["scale"].values())<.02
    assert all(x[0]==0 and x[1]>0 for x in champ["torque"].values())
    g=loadgenes()
    assert len(set(map(digest,g)))==4
    S=np.load("raw/selection.npz")["scores"]
    assert S.shape==(4,8,8,4,4) and not S[...,2:].any()
    assert np.array_equal(S[:,:,:,:3],np.repeat(S[:,:,:,:1],3,axis=3))
    stat=json.loads(Path("raw/selection.json").read_text())
    assert stat["n"]==1024 and np.max(stat["p99_ms"]["life"])<.2
    for i,j in enumerate(S[...,:2].sum(-1).mean((-1,-2)).argmax(1)):
        assert np.array_equal(g[i],panel()[i,j,:len(g[i])])
        assert digest(g[i]) in Path("LOCK.md").read_text()
    seal("champion",["frozen.sha256","raw/champion.json","gates.py","release.py"])
    check("champion")
    print("All four frozen champions passed",champ["utc"],flush=True)

if __name__=="__main__":
    validate()

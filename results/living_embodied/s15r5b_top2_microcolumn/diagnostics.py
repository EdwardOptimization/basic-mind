"""Descriptive cross-checks from sealed DNA, native probes and training records."""
import runtime
from pipeline import check, loadgenes, arms, dump
import csv
import numpy as np
check("frozen","champion","measured")
P=np.load('raw/blind.npz')['probe']
with open('results/evolution.csv') as fp:
    rows=list(csv.DictReader(fp))
data={}
for i,g in enumerate(loadgenes()):
    b=2*np.tanh(g.astype('d')*.5)
    gate=lambda x:.5+.5*np.tanh(x)
    v=P[i,:,:,42]
    r=data[arms[i]]=dict(leak=1.e-5+.00044*gate(b[28]-.6),pull=.006*gate(b[47]-.55),
        sharpen=.002+.056*gate(b[48]),trace=.48+.51*gate(.64+b[34]),
        progress_quartiles=np.quantile(v,[.25,.5,.75]).tolist(),negative=int((v<0).sum()),
        training_last10=[])
    for rep in (0,1):
        z=[x for x in rows if x["arm"]==arms[i] and int(x["rep"])==rep and int(x["gen"])>=66]
        assert len(z)==10
        r["training_last10"].append({k:np.mean([float(x[k]) for x in z]) for k in ("U","K","mean")})
pairs={}
for a,b in [(1,0),(3,2),(0,4),(3,5),(6,1),(7,3)]:
    t=P[a,...,45]-P[b,...,45]
    r=pairs[arms[a]+' minus '+arms[b]]=dict(gain=int((t>0).sum()),loss=int((t<0).sum()),tie=int((t==0).sum()))
    if a>=6:
        assert np.array_equal(P[a,...,:71],P[b,...,:71])
        r.update(probes_equal=True,over16_270_300_330=(P[a,...,77:80]>16).sum((0,1)).tolist(),
                 max_270_300_330=P[a,...,77:80].max((0,1)).tolist())
dump("results/diagnostics.json",dict(arms=data,pairs=pairs))

"""Offline matched observations, sorted independently of plot order. No other assets."""
import json
from pathlib import Path

import numpy as np
import torch

from ..checkpoint import safe, MODEL, materialize
from ..collect import RESULTS, FULL
from ..audit_results import read, D3_RESULTS, D3, PANELS
from .observability import estimate
from .history import indices


@torch.inference_mode()
def draw(run,data):
    suite=materialize(safe(MODEL))
    law=suite.prior_closed.risk_law
    previous=read(D3_RESULTS)
    traces={}
    src=data["risk_fixed_history.csv"]
    for code,arm,r,folder in (("7D-3",D3,previous,D3_RESULTS.parent),("7D-4",FULL,run,RESULTS)):
        ids = [i[1] for i in indices(r[PANELS[2]][arm]["records"])]
        with np.load(folder/"witness_public.npz",allow_pickle=False) as z:
            x,u=z["cobs"][ids],z["cact"][ids]
        with np.load(folder/"witness_substeps.npz",allow_pickle=False) as z:
            forces=z[arm+"/c"][ids,:,:,0]
        y=estimate(x,u,suite.full_agent.core,law)
        rows=[e for e in src if e["source"]==code]
        for i,row in enumerate(rows):
            assert row["world"]==r[PANELS[2]][arm]["records"][i]["world"]
            f=forces[i]
            assert np.isclose(float(f.max()),row["physical_N"],atol=1e-5,rtol=1e-6)
            batch=dict(force=f.max(-1),skin=y["response"][i,:,0],
                       impulse=y["impulse"][i].max(-1),loss=y["lost_abs"][i].max(-1))
            identifier=code+row["world"]
            ticks={k:[round(float(v),5) for v in a] for k,a in batch.items()}
            assert len(ticks["force"])==120 and len(ticks["skin"])==119
            traces[identifier]=ticks
    assert len(traces)==80
    template=Path(__file__).with_name("drawer_template.html").read_text()
    def js(a):
        return json.dumps(a,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    data["contact_viewer.html"]=template.replace("/*TABLE*/",js(src)).replace(
        "/*RANK*/",js(data["risk_calibration.json"]["results"])).replace("/*STREAMS*/",js(traces))

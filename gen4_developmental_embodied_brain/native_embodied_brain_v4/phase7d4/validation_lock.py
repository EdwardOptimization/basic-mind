"""Audit the chosen code on the six sealed development groups. No simulator access or ranking."""
import json
import hashlib
import torch
import numpy as np
from .checkpoint import safe, materialize, assemble
from .collect import CACHE, RESULTS, sha
from .sensory import hazard_parts
from .interoception import deficit, fit_law, contacts, public_returns, inverse_response
from .validate_dream import panels, emit_validation
from .planner import DreamPlanner


@torch.inference_mode()
def audit():
    torch.set_num_threads(1)
    w = materialize(assemble())
    ag = w.full_agent
    table = w.prior_closed.risk_law
    assert torch.equal(table, w.prior_open.risk_law)
    tape = safe(CACHE / "shared/contacts.pt")
    assert set(tape).isdisjoint({"ep_reward","y","r","reward","returns"})
    x,u = (tape[k][:,:33].flatten(0,1) for k in ("x","u"))
    n = 34 * 33
    inverse = inverse_response(x[:n],u[:n])
    assert torch.equal(inverse,w.world_model.inverse)
    real = contacts(x,u,inverse)
    public = public_returns(CACHE,range(40))
    y = deficit(real,x[:,0,22:26],public)
    rebuilt = fit_law(real[:n],y[:n])
    assert torch.equal(table,rebuilt)
    kin, crush = (t.sum(-1).numpy() for t in hazard_parts(real[n:],table))
    source = json.loads((RESULTS/"dream_development.json").read_text())
    base = {k: np.array(v) for k,v in source["data"].items()}
    np.testing.assert_array_equal(np.arange(34,40).repeat(33),base["group"])
    for k,a in (("public",public[n:]),("deficit",y[n:]),("impact",kin),("pressure",crush)):
        np.testing.assert_array_equal(base[k],a)
    # A new prediction on the fixed paid trajectories using the chosen reflex.
    # The real commands and scalars are from the collected behavior, not the new genes.
    p = DreamPlanner(ag.vision_encoder,w.ctx_encoder,w.world_model,w.prior_closed,w.prior_open,genes=ag.core.g)
    ctx = w.ctx_encoder(x[n::33],u[n::33])
    pred = []
    for i in range(6):
        j = n + 33*i
        candidates = torch.cat((torch.zeros(1,12),tape["design"][i+34]))
        for a,b in ((0,17),(17,33)):
            pred.append(emit_validation(x[j,0],u[j+a:j+b],ctx[i:i+1],candidates[a:b],ag,a==0,p))
    base.update({k:np.concatenate([part[k] for part in pred]) for k in pred[0]})
    results=panels(base)
    assert source["positive_both"] and (table[2]>=0).all()
    assert all(results[name][part]["severe_auc"] > .5 for name in ("all","drawer","peg")
               for part in ("measured","closed_dream"))
    return dict(code_sha=sha(RESULTS/"meta/G3D.i8"), earliest=34, groups=6, n=198,
                calibration_n=n, law_sha=hashlib.sha256(table.numpy().tobytes()).hexdigest(),
                training_only_refit_bit_exact=True, nonzero_coefficients=(table[2]>0).sum().item(),
                simulator_calls=0, conditional=results, predictions=base["closed_dream"].tolist(),
                boundary="Observed G0 trajectories. G3D changes only simulated candidate trajectories here. "
                         "First 34 groups used for fitting, last 6 for this audit, never for evolution.")


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))

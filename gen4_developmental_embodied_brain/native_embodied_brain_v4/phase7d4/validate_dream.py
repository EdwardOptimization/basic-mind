"""Forecast and independently score existing counted trials without calling physics."""
import argparse
import json
import numpy as np
import torch
from .checkpoint import safe
from .collect import CACHE, FULL, sha
from .v4_7d4_trainer import unpack_brain
from .contact_tape import N_FIT
from .planner import DreamPlanner, simulated_forecast, profile
from .interoception import contacts, deficit, public_returns, rank_auc
from .sensory import (SensoryContext, BlindPrior, ContactEnsemble, hazard_parts, score_summary,
                      M, D_H, D_IMPACT, free_coeff, shock, dynamic_coeff, summary_features)
from .world_model import validate


def corr(x, y):
    return float(np.corrcoef(x,y)[0,1]) if np.ptp(x) and np.ptp(y) else None


def measures(actual, severe, prediction):
    return dict(episodes=len(severe), drop=int((actual > .5).sum()), severe=int(severe.sum()),
                deficit_auc=rank_auc(actual > .5, prediction), severe_auc=rank_auc(severe, prediction),
                pearson=corr(actual, prediction))


def panels(data):
    r, ix, flag, loss = (data[k] for k in ("public", "row", "family", "deficit"))
    masks = dict(all=np.ones(len(r), bool), excluding_reference=ix > 0, closed=ix < 17,
                 open=ix >= 17, drawer=flag, peg=~flag, drawer_closed=flag & (ix < 17),
                 drawer_open=flag & (ix >= 17), peg_closed=~flag & (ix < 17), peg_open=~flag & (ix >= 17))
    fields = ["skin", "impact", "pressure", "measured", "given_actions", "closed_dream",
              "tick", "horizon"]
    return {name: {key: measures(loss[a], r[a] < -1., data[key][a]) for key in fields}
            for name, a in masks.items()}


def cost(summary, law):
    a, b = hazard_parts(summary, law)
    return (a+b).sum(-1).mean(0).numpy()


def command_replay(dyn, x0, actions):
    # Future observations are *not* supplied to the predictor.
    x = x0[None].expand(M, -1, -1)
    h = torch.zeros(M, x.shape[1], D_H)
    coeff = free_coeff(x0[:, 21:22], dyn.inverse)
    signals = []
    for t in range(120):
        u = actions[None, :, t].expand(M, -1, -1)
        nxt, rise, peak, h = dyn.tick(x, u, h)
        signals.append(torch.cat((nxt, .5 * (rise + shock(x, u, nxt, coeff)), peak, u), -1))
        x = nxt
    return torch.stack(signals, dim=2)


def emit_validation(x0, u, state, params, agent, closed, model):
    law = model.prior_net.risk_law
    dyn = model.model.start(state, x0[None])
    signals = simulated_forecast(dyn, x0, params, agent, closed=closed)
    # Estimate risk before the first attempt is reset on another layout. Only the
    # first 22 public channels and the encoded visual input at the first trial
    # serve as initial conditions. The proposed controls are known.
    cue = x0[22:26]
    y = model.forecast_stats(signals, dyn, cue)
    return {"closed_dream": cost(y, law), "tick": cost(profile(signals, cue), law),
            "horizon": cost(dyn.outcome(signals), law),
            "action_rmse": (signals[..., -4:].mean(0) - u).square().mean((1, 2)).sqrt().numpy(),
            "travel": score_summary(y, cue, law)[0].mean(0).numpy()}


def relay_report(agent, law):
    """Same frozen readout. No fitting, simulator queries or result flags on relay trials."""
    from .v4_7d4_brain_agent import local_response, fast_zero
    with np.load(CACHE / FULL / "relay.npz", allow_pickle=False) as t:
        x = t["obs"][..., :26].copy()
        u = t["act"]
        total = t["r"]
    bank = agent.core.response
    state = fast_zero((len(total),))
    features = np.zeros((len(x), 48), np.float32)
    seq = []
    for i in range(119):
        a, b = x[:,i], x[:,i+1]
        coeff = dynamic_coeff(torch.from_numpy(state[4]), bank)
        seq.append(shock(torch.from_numpy(a), torch.from_numpy(u[:,i]), torch.from_numpy(b),
                         coeff, torch.from_numpy(state[2][:,:3])))
        # Pre-action belief only. h is not used by the estimator or the sensor features.
        state = local_response(a,u[:,i],b,features,state,bank.numpy(),1.,.88,1.)
    senses = torch.stack(seq, 1)
    y = summary_features(torch.from_numpy(x[:,1:]), senses, torch.from_numpy(x[:,0,22:26]))
    im, st = (part.sum(-1).numpy() for part in hazard_parts(y, law))
    high = total < -1.
    slow = senses[:, :, 8].amax(-1).numpy()
    # Kinematic-jam diagnostic distinct from the thermal score.
    pair = senses[:,:,12].amax(-1).numpy()
    sustain = senses[:,:,13].amax(-1).numpy()
    return dict(n=len(total), severe=int(high.sum()),wrist_pair_auc=rank_auc(high,pair),
                tonic_compression_auc=rank_auc(high,sustain), source="retained relay demo tape only",
                impulse_auc=rank_auc(high, im), pressure_auc=rank_auc(high, st),
                stall_work_auc=rank_auc(high,slow), combined_auc=rank_auc(high, im+st),
                median_pressure=[float(np.median(st[z])) for z in (high, ~high)])


@torch.no_grad()
def summarize(filename, fitting=False):
    file = CACHE / "shared" / filename
    archive = safe(file)
    tape = safe(CACHE / "shared/contacts.pt")
    assert archive["contacts_sha256"] == sha(CACHE / "shared" / "contacts.pt")
    groups = range(N_FIT) if fitting else range(N_FIT, 40)
    x = tape["x"][groups.start:groups.stop, :33].flatten(0,1)
    u = tape["u"][groups.start:groups.stop, :33].flatten(0,1)
    ctx = SensoryContext()
    net = ContactEnsemble().eval()
    net.load_state_dict(archive["world_model"])
    ag = unpack_brain(safe(CACHE / FULL / "learner.pt")["agent"])
    pc, po = BlindPrior(), BlindPrior()
    pc.load_state_dict(archive["prior_closed"])
    po.load_state_dict(archive["prior_open"])
    probe = DreamPlanner(ag.vision_encoder, ctx, net, pc, po)
    law = pc.risk_law
    assert torch.equal(law, po.risk_law)
    state = ctx(x[::33], u[::33])
    cue = x[:, 0, 22:26]
    real = contacts(x, u, net.inverse)
    imp, jam = (a.sum(-1) for a in hazard_parts(real, law))
    inputs = state.repeat_interleave(33, dim=0)
    motor = net.start(inputs, x[:, 0])
    predicted = probe.forecast_stats(command_replay(motor, x[:, 0], u), motor, cue)
    data = dict(skin=x[:, 1:, [10,11,21]].amax((1,2)).numpy(), measured=(imp + jam).numpy(),
                impact=imp.numpy(), pressure=jam.numpy(), given_actions=cost(predicted, law),
                family=(cue[:, 2] > .4).numpy(), row=np.arange(len(x)) % 33,
                group=np.repeat(list(groups),33))
    # Future poses and actions are used solely to quantify prediction error.
    rows = []
    for i, group in enumerate(groups):
        param = torch.cat((torch.zeros(1,12), tape["design"][group]))
        for lo, hi in [(0,17),(17,33)]:
            z = slice(33*i+lo,33*i+hi)
            rows.append(emit_validation(x[33*i,0], u[z], state[i:i+1], param[lo:hi], ag, not lo, probe))
    data.update({k: np.concatenate([row[k] for row in rows]) for k in rows[0]})
    data["public"] = public_returns(CACHE, groups)
    data["deficit"] = deficit(real, cue, data["public"])
    readout = panels(data)
    report = dict(model_sha=sha(file), physics_calls=0, fitted_only=fitting,
                  fitting_groups=34, validation_groups=list(groups),
                  command_replay=validate(net, inputs, x, u), conditional=readout,
                  relay=relay_report(ag, law),
                  forecast_action_rmse=float(data["action_rmse"].mean()),
                  positive_both=all(readout["all"][key][y] > .50 for key in
                                    ("measured","given_actions","closed_dream")
                                    for y in ("deficit_auc","severe_auc")),
                  data={k: a.tolist() for k,a in data.items()})
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", default="wm.pt")
    cli.add_argument("--fitting-only", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(summarize(args.weights, args.fitting_only), allow_nan=False, indent=2))

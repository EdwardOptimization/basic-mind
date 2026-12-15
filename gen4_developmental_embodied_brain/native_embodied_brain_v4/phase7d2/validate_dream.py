"""Before opening the benchmark, rank actions in the existing development tape.

For each proposal only the reference first try, the proposed motor parameters and
the reference first image go into planning. Eval targets are the recorded sensory
consequences of those exact controls, on independently reset poses. No new worlds.
"""

import json
import argparse

import numpy as np
import torch

from .checkpoint import safe
from .collect import CACHE, FULL, sha
from .v4_7d2_trainer import unpack_brain
from .contact_tape import N_FIT
from .planner import DreamPlanner, simulated_forecast, profile
from .sensory import SensoryContext, BlindPrior, ContactEnsemble, score_summary, shock, summary_features


def corr(x, y):
    a = torch.corrcoef(torch.stack([x, y]))[0, 1]
    return float(a.nan_to_num())


def detail(prediction, truth, cue):
    p, r = score_summary(prediction, cue)
    actual, risk = score_summary(truth, cue)
    sensed = actual - 2.7 * risk
    objective = p - 2.7 * r
    index = int((objective.mean(0) - 0.85 * objective.std(0, unbiased=False)).argmax())
    return dict(
        travel_r=corr(p.mean(0), actual),
        risk_r=corr(r.mean(0), risk),
        proxy_r=corr(objective.mean(0), sensed),
        score_at_selected=float(sensed[index]),
        mean_random=float(sensed.mean()),
        peak_at_selected=float(truth[index, 2]),
        peak_average=float(truth[:, 2].mean()),
        reach_at_selected=float(truth[index, 0]),
        reach_average=float(truth[:, 0].mean()),
    )


@torch.no_grad()
def summarize(filename):
    file = CACHE / "shared" / filename
    archive = safe(file)
    tape = safe(CACHE / "shared/contacts.pt")
    assert archive["contacts_sha256"] == sha(CACHE / "shared" / "contacts.pt")
    x, u = tape["x"], tape["u"]
    ctx = SensoryContext()
    net = ContactEnsemble()
    net.load_state_dict(archive["world_model"])
    ag = unpack_brain(safe(CACHE / FULL / "learner.pt")["agent"])
    pc, po = BlindPrior(), BlindPrior()
    pc.load_state_dict(archive["prior_closed"])
    po.load_state_dict(archive["prior_open"])
    probe = DreamPlanner(ag.vision_encoder, ctx, net, pc, po)
    readout = {}
    for mode, closed in enumerate((True, False)):
        rows = []
        for ix in range(N_FIT, len(x)):
            condition = ctx(x[ix, 0], u[ix, 0])[None]
            x0 = x[ix, 0, 0]
            cue = x0[22:26]
            dynamics = net.start(condition, x0[None])
            offset = mode * 16
            params = tape["design"][ix, offset : offset + 16]
            signals = simulated_forecast(dynamics, x0, params, ag, closed=closed)
            sensor = x[ix, offset + 1 : offset + 17]
            actual = summary_features(sensor[:, 1:], shock(sensor[:, :-1], sensor[:, 1:]), cue)
            fit = probe.forecast_stats(signals, dynamics, cue)
            true_u = u[ix, offset + 1 : offset + 17]
            step_u = signals[..., -4:].mean(0)
            err = (true_u - step_u).square().mean().sqrt()
            tick = profile(signals, cue)
            long = dynamics.outcome(signals)
            rows.append(
                dict(
                    group=ix,
                    observation_rmse=float(
                        (sensor[:, 1:] - signals.mean(0)[:, :-1, :42]).square().mean().sqrt()
                    ),
                    reissued_control_rmse=float(err),
                    tick=detail(tick, actual, cue),
                    joint=detail(long, actual, cue),
                    fused=detail(fit, actual, cue),
                )
            )
        which = "closed" if closed else "open"
        readout[which] = dict(
            count=16 * len(rows),
            rows=rows,
            average={
                m: {k: float(np.mean([row[m][k] for row in rows])) for k in rows[0][m]}
                for m in ("tick", "joint", "fused")
            },
        )
    return dict(
        model_sha=sha(file),
        physics_calls=0,
        development_only=True,
        command_replay=archive["stats"]["validation"],
        conditional=readout,
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--weights", default="wm.pt")
    torch.set_num_threads(1)
    print(json.dumps(summarize(args.parse_args().weights), allow_nan=False, indent=2))

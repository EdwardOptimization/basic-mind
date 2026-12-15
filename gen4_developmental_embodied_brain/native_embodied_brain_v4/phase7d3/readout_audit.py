"""Replay the public sensory channel of the contact witness, without another simulation.

This instrument is external to the benchmark. It has no model or simulator writes.
The observer never participates in action selection and cannot return data to it.
"""

import copy
import hashlib
import json

import numpy as np
import torch

from .audit_results import OUT, PANELS, read
from .checkpoint import MODEL, materialize, safe
from .collect import FULL, RESULTS, sha
from .transfer_diagnostics import servo_force


def moments(value):
    q = np.asarray(value, dtype=np.float64)
    return dict(
        n=int(q.size),
        mean=float(q.mean()),
        median=float(np.median(q)),
        p95=float(np.quantile(q, 0.95)),
        maximum=float(q.max()),
    )


@torch.no_grad()
def replay(z, tape, key, recipient, metadata):
    obs, issued = tape[key + "obs"], tape[key + "act"]
    telemetry = z["telemetry"][FULL + "/" + key]
    assert len(obs) == len(issued) == len(telemetry)
    assert all(
        hashlib.sha256(x.tobytes()).hexdigest() == tel["observations"]
        and hashlib.sha256(u.tobytes()).hexdigest() == tel["actions"]
        for x, u, tel in zip(obs, issued, telemetry, strict=True)
    )
    agent = copy.deepcopy(recipient)
    visual = copy.deepcopy(recipient)
    cortical = copy.deepcopy(recipient)
    holds, vis, zero, via, local, total = [], [], [], [], [], []
    for index, theta in metadata:
        x, u = obs[index], issued[index]
        agent.sleep_consolidate(theta)
        visual.sleep_consolidate(theta)
        cortical.sleep_consolidate(np.zeros(12, np.float32))
        for t in range(120):
            h = agent.u_hold.copy()
            acts = agent.act(x[t])
            assert np.array_equal(acts, u[t]), (key, index, t, acts, u[t])
            holds.append(h)
            total.append(x[t, :22])
            if key == "c":
                y = x[t].copy()
                y[26:] = 0
                vis.append(np.abs(visual.act(y) - acts))
                zero.append(np.abs(cortical.act(x[t]) - acts))
            else:
                # Use the same exact step and sensory history for this readout ablation.
                control = agent.core
                pt = torch.from_numpy(x[t, :22])
                aff = control.affinity(torch.from_numpy(x[t, :26]))
                hf, hs = agent.h_fast, control.event_readout(agent.h_slow, control.genome)
                core_u = control.read_motor(
                    control.motor_features(pt, hf, hs), hs, aff, control.infant(pt, hf)
                )
                baseline = torch.tanh(core_u) * control.motor_guard(pt[10:22], torch.zeros(1))
                baseline[:3] -= (aff @ control.admittance) * pt[5:8]
                local.append(baseline.clamp(-1.0, 1.0).numpy())
                via.append(acts)
            if t + 1 < 120:
                for arm in (agent, visual, cortical) if key == "c" else (agent,):
                    arm.on_step_feedback(x[t], u[t], x[t + 1])
    hold = np.array(holds).reshape(-1, 120, 4)
    x = np.array(total).reshape(-1, 120, 22)
    stats = dict(trials=len(metadata), commands_checked=len(holds), exact=True)
    if key == "c":
        stats.update(
            retinal_zero_delta=moments(np.array(vis)[:, :3]),
            no_theta_delta=moments(np.array(zero)[:, :3]),
            abs_hold_after5=moments(abs(hold[:, 5:, :3])),
        )
    else:
        # Static neutral command ignoring viscous drag, for post hoc diagnostics only.
        base, gain = {
            "a": ([0, 0, 0.018], [0.18, 0.18, 0.102]),
            "b": ([-0.04, 0, 0.028], [0.14, 0.18, 0.052]),
        }[key]
        neutral = (x[..., :3] * [0.20, 0.20, 0.16] - base) / gain
        error = np.abs(hold[..., :3] - neutral)
        loaded = x[..., [10, 11, 21]].max(-1) > 0.53
        actual = servo_force(key, np.array(total), np.array(via))
        before = servo_force(key, np.array(total), np.array(local))
        delta = np.abs(actual) - np.abs(before)
        stats.update(
            hold_error_first5=moments(error[:, :5]),
            hold_error_after5=moments(error[:, 5:]),
            hold_error_by_axis_after5=[moments(axis) for axis in error[:, 5:].transpose(2, 0, 1)],
            hold_error_loaded=moments(error[loaded]) if loaded.any() else None,
            total_instant_delta_N=moments(delta),
            force_raised_over_point1=int((delta > 0.1).sum()),
            force_lowered_over_point1=int((delta < -0.1).sum()),
        )
    return stats


def main():
    torch.set_num_threads(16)
    archive = RESULTS / "witness_public.npz"
    assert sha(archive) == read(RESULTS / "witness_contacts.json")["public_sha256"]
    z = read(OUT)
    full = materialize(safe(MODEL)).full_agent
    actions = z["planning_telemetry"][FULL]
    rows = z[PANELS[2]][FULL]["records"]
    second = []
    i = 0
    for record, plan in zip(rows, actions, strict=True):
        second.append((i + 1, plan["best_params"]))
        i += 2 + record["persistence_trials"]
    assert len(second) == 40
    first = [(j, np.zeros(12, np.float32)) for j in range(30)]
    with np.load(archive, allow_pickle=False) as tape:
        payload = {
            k: replay(z, tape, k, full, members)
            for k, members in (("a", first), ("b", first), ("c", second))
        }
    print(
        json.dumps(dict(physics_calls=0, source=sha(archive), check=payload), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()

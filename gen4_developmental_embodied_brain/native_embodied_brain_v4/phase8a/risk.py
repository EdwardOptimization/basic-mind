"""Passive grading of locked predictions. No fitting, physics calls or feature feedback."""

import numpy as np
import torch

from native_embodied_brain_v4.phase7d4.checkpoint import safe
from native_embodied_brain_v4.phase7d4.genome import decode, ZERO
from native_embodied_brain_v4.phase7d4.sensory import (
    contact_history,
    summary_features,
    hazard_parts,
)
from .panel import ARMS, LAYERS, R, MODEL, verify
from .analysis import export
from .evidence import chosen, read, limit


def rank(rows, score, endpoint="over"):
    cases = [v[score] for v in rows if v[endpoint]]
    controls = [v[score] for v in rows if not v[endpoint]]
    n = len(cases) * len(controls)
    wins = sum(a > b for a in cases for b in controls)
    ties = sum(a == b for a in cases for b in controls)
    return dict(
        cases=len(cases),
        controls=len(controls),
        pairs=n,
        wins=wins,
        ties=ties,
        auc=(wins + ties * 0.5) / n if n else None,
    )


def ratio(x, y):
    return x / y if y > 0 else None


def dist(rows, name):
    a = [r[name] for r in rows if r[name] is not None]
    q = np.quantile(a, [0.5, 0.95, 1.0], method="linear").tolist() if a else [None] * 3
    return {
        name + "_" + k: v
        for k, v in zip(["n", "median", "p95", "max"], [len(a), *q], strict=True)
    }


@torch.inference_mode()
def measures():
    assert (R / "primary/DONE.json").exists()
    torch.set_num_threads(1)
    model = safe(MODEL)
    genes = {"3": decode(model["gene"].numpy()).tolist(), "0": decode(ZERO).tolist()}
    inverse = model["world_model"]["inverse"]
    law = model["prior_closed"]["risk_law"]
    panel = verify()["panel"]
    result = []
    for job in sorted(panel["jobs"]):
        if not job.startswith("C"):
            continue
        root = R / "primary" / job
        source = read(root / "metrics.json")
        with np.load(root / "tape.npz", allow_pickle=False) as tape:
            obs, act, f = tape["obs"], tape["act"], tape["force"]
        for i, e in enumerate(source["episodes"]):
            k, arm = e["key"], e["arm"]
            if arm.startswith("att1"):
                continue
            meta = panel["targets"][k]
            ref, prior, awake = ARMS[arm]
            p = source["decisions"][k][ref]
            a = p["result"]
            j = 0 if prior else chosen(a)
            dy = a["shortlist"][j]["dynamics"]
            anchor = a["shortlist"][0]["dynamics"]
            # An additional prior-only trial inherits the search's shadow-free forecast for
            # the exact same prior vector. 03E0 instead deliberately changes the awake genome.
            fore = p["planner"]
            g = genes[fore]
            x, u = torch.from_numpy(obs[i, :, :26]), torch.from_numpy(act[i])
            h = contact_history(x, u, inverse)
            dose = summary_features(x[1:], h, x[0, 22:26])
            assert h.shape == (119, 16) and dose.shape == (34,)
            kin, pressure = hazard_parts(dose, law)
            real = (kin * g[25] / 0.52 + pressure * g[26] / 0.60).tolist()
            seen = max(real)
            high = max(dy[-4:-2])
            pred_kin = max(dy[9], dy[25])
            actual_kin = float(h[:, 2].max())
            assert actual_kin == max(float(dose[4]), float(dose[20]))
            pair_cap = [
                min(g[22], float(np.float32(anchor[m]) + np.float32(g[23])))
                for m in (-4, -3)
            ]
            alarm = any(v > w for v, w in zip(real, pair_cap, strict=True))
            assert (not bool(dy[-1])) == any(
                dy[m] > pair_cap[jj] for jj, m in enumerate((-4, -3))
            )
            force = f[i, :, :, 0]
            max_force = float(force.max())
            cutoff = limit(e)
            over = np.argwhere(force > cutoff)
            hit = bool(len(over))
            frame, substep = over[0].tolist() if hit else [-1, -1]
            peak_frame, peak_sub = map(
                int, np.unravel_index(int(force.argmax()), force.shape)
            )
            result.append(
                dict(
                    key=k,
                    seed=meta["seed"],
                    layer=meta["layer"],
                    arm=arm,
                    source=p["source"],
                    planner=fore,
                    online=awake,
                    forecast="anchor" if prior else "chosen",
                    forecast_aligned=int(awake == fore),
                    selected=j,
                    admitted=int(dy[-1]),
                    alarm_seen=int(alarm),
                    alarm_seen_absolute=int(seen > g[22]),
                    upper_early=dy[-4],
                    upper_late=dy[-3],
                    upper=max(dy[-4:-2]),
                    cap_early=pair_cap[0],
                    cap_late=pair_cap[1],
                    absolute=g[22],
                    seen_early=real[0],
                    seen_late=real[1],
                    seen=seen,
                    kin=actual_kin,
                    kin_pred=pred_kin,
                    kin_ratio=ratio(actual_kin, pred_kin),
                    seen_ratio=ratio(seen, high),
                    kin_t=int(h[:, 2].argmax()),
                    skin=float(h[:, 0].max()),
                    pressure=float(pressure.sum()),
                    impact=float(kin.sum()),
                    peak_N=max_force,
                    limit_N=cutoff,
                    peak_ratio=max_force / cutoff,
                    peak_t=peak_frame,
                    peak_sub=peak_sub,
                    over=int(hit),
                    first_over_t=frame,
                    first_over_sub=substep,
                    over_before_last=int(hit and frame < 119),
                    last_sample_max_N=float(force[:, 2].max()),
                    endpoint_missed=int(hit and force[:, 2].max() <= cutoff),
                    damaged=int(e["damaged"]),
                    collateral=int(e["collateral_fragile_broken"]),
                    solved=int(e["success"]),
                )
            )
    assert len(result) == 1728
    return result


def report(rows):
    stats = []
    tail = []
    for arm in ARMS:
        for layer in ("ALL", "DRAWER", "PEG", *LAYERS):
            rr = [
                r
                for r in rows
                if r["arm"] == arm
                and (
                    layer == "ALL"
                    or r["layer"] == layer
                    or (layer == "DRAWER" and r["layer"][0] != "Q")
                    or (layer == "PEG" and r["layer"][0] == "Q")
                )
            ]
            over = [r for r in rr if r["over"]]
            proto = dict(arm=arm, layer=layer, n=len(rr), over=len(over))
            t = dict(
                **proto,
                unflagged=sum(r["admitted"] for r in over),
                sensed_unflagged=sum(1 - r["alarm_seen"] for r in over),
                all_admitted=sum(r["admitted"] for r in rr),
                endpoint_missed=sum(r["endpoint_missed"] for r in rr),
            )
            for score in (
                "upper",
                "kin",
                "seen",
                "skin",
                "pressure",
                "impact",
                "peak_N",
            ):
                m = rank(rr, score)
                for v in ("pairs", "wins", "ties", "auc"):
                    t[score + "_" + v] = m[v]
            stats.append(t)
            for population, items in (("all", rr), ("over", over)):
                q = dict(**proto, subset=population)
                for metric in (
                    "peak_N",
                    "peak_ratio",
                    "kin_ratio",
                    "seen_ratio",
                    "kin",
                    "upper",
                    "seen",
                ):
                    q.update(dist(items, metric))
                tail.append(q)
    return stats, tail


def outputs():
    rows = measures()
    scores, tail = report(rows)
    return {
        "risk_worlds.csv": rows,
        "risk_auc.csv": scores,
        "risk_tail.csv": tail,
        "overload_events.csv": [r for r in rows if r["over"]],
    }


if __name__ == "__main__":
    export(outputs())

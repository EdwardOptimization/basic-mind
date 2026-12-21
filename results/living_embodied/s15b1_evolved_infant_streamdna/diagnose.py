"""Offline summaries only. Full uses all eight cases per body including falls."""

from stats import F, R, FIELDS, ARMS, dump, table
from evolve import check
import numpy as np


def decode(g):
    b = 2 * np.tanh(np.asarray(g, float) * 0.5)

    def gate(z):
        return 0.5 + 0.5 * np.tanh(z)

    return b, dict(
        weight_leak=0.00001 + 0.00044 * gate(b[28] - 0.6),
        fast=0.01 + 0.28 * gate(b[29]),
        slow=0.0004 + 0.022 * gate(b[30]),
        balance_time_factor=0.015 + 1.8 * gate(b[31] - 0.85),
        context_speed=b[32],
        context_tilt=b[33],
        eligibility=0.48 + 0.51 * gate(0.64 + b[34]),
        response_rate=0.01 + 0.17 * gate(b[44] - 0.45),
        color=0.96 * gate(0.72 + b[45]),
        beta_birth=0.18 + 1.64 * gate(b[46] - 0.45),
        prototype_rate=0.006 * gate(b[47] - 0.55),
        beta_rate=0.002 + 0.056 * gate(b[48]),
        beta_bias=b[49],
        beta_speed=b[50],
        beta_tilt=b[51],
        radius=1.035 + 0.39 * gate(b[52] - 0.26),
        angle=0.19 + 0.65 * gate(b[53] - 0.15),
        mix=0.53 + 0.465 * gate(0.54 + b[54]),
        link=0.036 * b[55],
        progress=7 * b[56],
        deficit=2 * b[57],
        baseline_rate=0.004 + 0.09 * gate(b[58] - 0.45),
        damping=0.6 * gate(b[59] - 0.64),
        m=b[35:38].tolist(),
        sigma=b[38:41].tolist(),
        p=b[41:44].tolist(),
    )


def diagnostics(write=False):
    check("dev")
    g = np.load(F)["g"]
    b, params = decode(g)
    x = np.load(R / "dev.npz")["rows"]
    with np.load(R / "training.npz") as tr:
        z = tr["c"].reshape(-1, 32, 4, 10)
        s = tr["secs"]
    phases = []
    for sec in [180, 330]:
        sub = z[s == sec]
        for start in range(0, len(sub), 10):
            group = sub[start : start + 10].reshape(-1, 4, 10)
            offset = (s == 180).sum() if sec == 330 else 0
            phases.append(
                dict(
                    first=offset + start + 1,
                    last=offset + start + len(group) // 32,
                    seconds=sec,
                    quad_health=group[:, :3, 0].mean(),
                    crawler_health=group[:, 3, 0].mean(),
                    storm=group[:, :, 1].mean(),
                    adapt=group[:, :, 2].mean(),
                    read=group[:, :, 3].mean(),
                    repair=group[:, :, 4].mean() if sec == 330 else "",
                    upright=group[:, :, 7].mean(),
                    success=group[:, :, 8].mean(),
                    **{f: group[:, i, 8].mean() for i, f in enumerate(FIELDS)},
                )
            )
    points = []
    for a, arm in enumerate(ARMS):
        for k, name in enumerate(FIELDS):
            y = x[32 * a + 8 * k : 32 * a + 8 * k + 8]
            for left, right in [
                (0, 5),
                (5, 10),
                (10, 15),
                (15, 20),
                (20, 25),
                (25, 30),
                (10, 30),
                (30, 40),
                (40, 50),
                (50, 60),
                (30, 60),
                (60, 70),
                (70, 90),
                (90, 120),
                (120, 180),
                (180, 210),
                (210, 270),
                (270, 300),
                (300, 310),
                (310, 330),
                (300, 330),
            ]:
                w = y[:, left:right]
                points.append(
                    dict(
                        arm=arm,
                        field=name,
                        start=left,
                        end=right,
                        alive=int((y[:, :right, 2].min(1) > 0).sum()),
                        progress=w[:, :, 0].mean() * 20,
                        xy=w[:, :, 9].mean() * 1000,
                        hits=int(w[:, :, 1].sum()),
                        beta=w[:, :, 10].mean(),
                        r_intact=(w[:, :, 11] * 50 / w[:, :, 13]).mean(),
                        r_impaired=(w[:, :, 12] * 50 / w[:, :, 14]).mean(),
                        rhythm_sq=w[:, :, 15].mean(),
                        balance_sq=w[:, :, 16].mean(),
                        slow1_sq=w[:, :, 17].mean(),
                        slow2_sq=w[:, :, 18].mean(),
                        mean_up=w[:, :, 7].mean(),
                    )
                )
    # Local derivative at zero, neutral context. Residual linearization only, no rollout.
    jac = b[16:28].reshape(3, 4) @ b[:16].reshape(4, 4)
    jac *= np.array([0.003, 0.075, 0.16, 12])
    jac *= np.array([0.038, params["fast"], params["slow"]])[:, None]
    jac[0, 0] -= params["weight_leak"]
    jac[1, 1] -= params["fast"]
    jac[2, 2] -= params["slow"]
    params["delta_derivatives_at_zero_ctx1_tau1"] = jac.tolist()
    resp = []
    for r in [0.0, 0.25, 0.5, 0.75, 1.0]:
        row = dict(r=r, mean=0.5)
        for key, low, span in [
            ("m", 0.12, 2.48),
            ("sigma", 0.012, 0.203),
            ("p", 0.02, 1.98),
        ]:
            c, u, v = params[key]
            row[key] = low + span * (0.5 + 0.5 * np.tanh(c + u * r + v * 0.5))
        resp.append(row)
    params["channel_at_fixed_mean"] = resp
    files = {
        "windows.csv": table(points),
        "blocks.csv": table(phases),
        "decoded.json": dump(params),
    }
    for key, val in files.items():
        if write:
            (R / key).write_text(val)
        else:
            assert (R / key).read_text() == val
    return params


if __name__ == "__main__":
    print(dump(diagnostics(True)))

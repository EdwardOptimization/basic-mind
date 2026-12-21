import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run import R, F, FIELDS, ARMS, SEEDS, orjobs, check
import numpy as np
import csv, json, hashlib


def save(name, fields, rows):
    with (R / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def results():
    check()
    z = np.load(R / "oracle_raw.npz")
    q = np.load(R / "search.npz")
    rows = []
    groups = {}
    for idx, (field, seed, _, slot) in enumerate(orjobs()):
        x = z["blocks"][idx]
        v = x[:, 0].sum() / 1.5
        up = x[:, 2].min()
        ok = int(up > 0 and v >= 40)
        hit = int(x[:, 1].sum())
        bad = np.where(x[:, 2] <= 0)[0]
        orient = x[:, 36:44].sum(0)
        speed = 1000 * x[:, 28:36].sum(0) / np.maximum(1, orient)
        n = [8, 8, 8, 6, 6, 8, 6][field]
        g = x[:, 20 : 20 + n].mean(0)
        mask = [10, 160, 0, 40, 32, 0, 0][field]
        hurt = np.array(
            [bool((170 if field == 2 else mask) >> k & 1) for k in range(n)]
        )
        rows.append(
            dict(
                field=F[field],
                seed=seed,
                mask=mask,
                core=int(field < 4),
                winner=int(q["chosen"][slot]),
                weight_sha256=hashlib.sha256(q["weights"][slot].tobytes()).hexdigest(),
                progress_mm_s=v,
                actual_xy_mm_s=x[:, 8].mean() * 1000,
                first3_mm_s=x[:3, 0].sum() / 0.15,
                upright=int(up > 0),
                min_up=up,
                min_substep=x[:, 3].min(),
                mean_up=x[:, 9].mean(),
                first_failed_second=int(bad[0]) if len(bad) else "",
                captures=hit,
                ok=ok,
                with_capture=int(ok and hit > 0),
                directions_observed=int(sum(orient >= 50)),
                directions_positive=int(sum((orient >= 50) & (speed >= 40))),
                beta=x[:, 12:20].mean(),
                g_ratio=g[hurt].mean() / g[~hurt].mean() if hurt.any() else "",
                checks=int(x[:, 4].sum()),
                max_torque=x[:, 10].max(),
                p99_ms=z["p99"][idx],
                trace_sha256=z["sha"][idx].tobytes().hex(),
            )
        )
    for slot, field in enumerate(FIELDS):
        part = rows[slot * 8 : slot * 8 + 8]
        agg = {
            key: sum(r[key] for r in part)
            for key in ["ok", "with_capture", "upright", "captures"]
        }
        agg.update(
            {
                key: np.mean([r[key] for r in part])
                for key in [
                    "first3_mm_s",
                    "progress_mm_s",
                    "actual_xy_mm_s",
                    "directions_observed",
                    "directions_positive",
                    "mean_up",
                    "beta",
                ]
            }
        )
        agg.update(
            speed_pass=sum(int(r["progress_mm_s"] >= 40) for r in part),
            first3_upright=int(
                (z["blocks"][8 * slot : 8 * slot + 8, :3, 2].min(1) > 0).sum()
            ),
            finalists_upright=int((q["up"][slot] > 0).sum()),
            finalists_success=int(
                ((q["speeds"][slot] >= 40) & (q["up"][slot] > 0)).sum()
            ),
        )
        groups[F[field]] = agg
    save("oracle", list(rows[0]), rows)
    save(
        "per_seed",
        "field,seed,arm,mask,pre_upright,health_mm_s,pure_mm_s,actual_xy_mm_s,upright,captures,ok,with_capture,beta,g_ratio,checks,max_torque,p99_ms".split(
            ","
        ),
        [],
    )
    save(
        "paired",
        "field,seed,comparison,full_ok,other_ok,delta_ok,delta_mm_s".split(","),
        [],
    )
    core = rows[:32]
    count = sum(r["ok"] for r in core)
    assert count < 26
    s = dict(
        stage="S1.5-B0",
        decision="STOP_ORACLE",
        oracle=dict(
            core=count,
            n=32,
            required=26,
            rate=count / 32,
            with_capture=sum(r["with_capture"] for r in core),
            upright=sum(r["upright"] for r in core),
            speed_pass=sum(int(r["progress_mm_s"] >= 40) for r in core),
            fields=groups,
        ),
        part1=dict(
            status="NOT_RUN",
            reason="Oracle < 26/32",
            arms={a: None for a in ARMS},
            paired=None,
            infant_lives=0,
        ),
        advance=False,
    )
    (R / "summary.json").write_text(json.dumps(s, indent=2, allow_nan=False) + "\n")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    results()

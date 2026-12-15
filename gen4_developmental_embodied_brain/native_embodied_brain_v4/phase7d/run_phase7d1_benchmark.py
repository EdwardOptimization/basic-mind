"""One frozen training run, the original held-out evaluation and independent safe replay."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from native_embodied_brain_v4.phase7c_bis.run_phase7cbis_benchmark import measure_1thread_cpu_latency_ms
from .budget import merge_ledgers, protect_rng
from .checkpoint import MODEL, freeze, safe, materialize
from .collect import RESULTS, sha
from .evaluation import SEEDS, primary, extra_controls
from .v4_7d1_ledger import GlobalSimLedger, trace_split_policy_step_flops

OUT = RESULTS / "v4_7d1_benchmark_results.json"
REPLAY = RESULTS / "v4_7d1_replay.json"


def source_pins():
    here = Path(__file__).resolve().parent
    pins = {}
    for base in (here, here.parent / "phase7c_bis"):
        for name in sorted(base.glob("*.py")):
            pins[str(name.relative_to(here.parent))] = sha(name)
    return pins


def run_benchmark(threads=16, load_models_path=None, out_json_path=None):
    torch.set_num_threads(int(threads))
    start = time.monotonic()
    trained = load_models_path is None
    out_path = Path(out_json_path or (OUT if trained else REPLAY))
    if out_path.exists():
        raise FileExistsError(out_path)
    path = MODEL if trained else Path(load_models_path)
    protocol = RESULTS / "FROZEN.json"
    if trained:
        blob = freeze(path)
        meta = dict(
            sha256=sha(path),
            code=source_pins(),
            seeds=list(SEEDS),
            unix_sec=time.time(),
            model=path.name,
            evaluation="Unmodified original layouts, evaluator and planner",
            validation="Supplementary matched diagnostics are metered separately",
        )
        with protocol.open("x") as f:
            json.dump(meta, f, indent=2)
    else:
        blob = safe(path)
        meta = json.loads(protocol.read_text())
        assert meta["sha256"] == sha(path)
        assert meta["seeds"] == list(SEEDS)
    suite = materialize(blob)
    print("Frozen model", path, meta["sha256"], "thread count", torch.get_num_threads(), flush=True)
    result, evaluation, sample = primary(suite)
    print("All six arms", result["overall_scoreboard"], flush=True)
    extra, diagnostic = extra_controls(suite, result["raw_transcripts"])
    meters, latency = {}, {}
    suite.full_agent.clear_consolidated_theta()
    for key, label, agent in (
        ("full_brain", "full_brain_1thread", suite.full_agent),
        ("static_vla_chunk_query", "static_vla_1thread", suite.vla_agent),
    ):
        latency[label] = measure_1thread_cpu_latency_ms(agent, sample, n_warmup=30, n_steps=200)
        meters[key] = trace_split_policy_step_flops(agent, sample)
    assert torch.get_num_threads() == int(threads)
    train = GlobalSimLedger(**blob["training_ledger"])
    effective = merge_ledgers(train, evaluation, diagnostic)
    # Replay does not re-run training. Retain the identical source exposure for audit.
    result.update(
        phase="Native Embodied Brain V4 Phase 7D-1",
        mode="train_and_eval" if trained else "replay_from_checkpoint",
        seeds=list(SEEDS),
        threads=torch.get_num_threads(),
        elapsed_sec=time.monotonic() - start,
        latency_ms=latency,
        compute_flops_split=meters,
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            mujoco=mujoco.__version__,
            numpy=np.__version__,
        ),
        global_sim_ledger=effective.to_dict(),
        primary_eval_ledger=evaluation.to_dict(),
        physical_this_run=effective.to_dict()
        if trained
        else merge_ledgers(evaluation, diagnostic).to_dict(),
        train_stats=blob["train_stats"],
        mechanism_controls=extra,
        checkpoint_sha256=sha(path),
    )
    assert result["checkpoint_sha256"] == meta["sha256"]
    with out_path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("Output", out_path, "latency", latency, "ledger", effective.to_dict(), flush=True)
    return result


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--threads", type=int, default=16)
    args.add_argument("--load-models", type=Path)
    args.add_argument("--out", type=Path)
    cfg = args.parse_args()
    protect_rng(run_benchmark, cfg.threads, cfg.load_models, cfg.out)


if __name__ == "__main__":
    main()

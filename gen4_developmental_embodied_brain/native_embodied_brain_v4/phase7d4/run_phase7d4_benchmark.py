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
from .collect import RESULTS, CACHE, sha
from .evaluation import SubstepAudit, SEEDS, primary, extra_controls
from .v4_7d4_ledger import GlobalSimLedger, trace_split_policy_step_flops

OUT = RESULTS / "v4_7d4_benchmark_results.json"
REPLAY = RESULTS / "v4_7d4_replay.json"


def source_pins():
    here = Path(__file__).resolve().parent
    pins = {}
    for base in (here, here.parent / "phase7c_bis"):
        for name in sorted([*base.glob("*.py"), *base.glob("*.sh"), *base.glob("tests/*.py")]):
            pins[str(name.relative_to(here.parent))] = sha(name)
    return pins


PROTOCOL = RESULTS / "FROZEN.json"
PLAN = RESULTS / "EVAL_PLAN.md"
START = RESULTS / "PRIMARY_STARTED.json"


def seal():
    torch.set_num_threads(1)
    assert not any(p.exists() for p in (MODEL, PROTOCOL, START, OUT, REPLAY))
    plan = sha(PLAN)
    assert plan == "49f9c7b37efe4b776dc09009d5f52512df820025edc110a4d7cf688dfe0a5a7d"
    stats = json.loads((RESULTS / "dream_development.json").read_text())
    assert stats["model_sha"] == sha(CACHE / "shared/wm.pt")
    assert stats["positive_both"] and stats["validation_groups"] == list(range(34,40))
    assert stats["command_replay"]["n_episodes"] == 198 and not stats["physics_calls"]
    lock = json.loads((RESULTS / "validation_lock.json").read_text())
    assert lock["training_only_refit_bit_exact"] and lock["n"]==198
    assert sha(RESULTS / "meta" / "G3D.i8")==lock["code_sha"]
    from .meta_verify import validate as verify_gene
    e = verify_gene()
    blob = freeze()
    assert e == blob["train_stats"]["meta"]
    meta_dir = RESULTS / "meta"
    upstream = RESULTS / "upstream.before.json"
    meta = dict(
        sha256=sha(MODEL),
        code=source_pins(),
        seeds=list(SEEDS),
        unix_sec=time.time(),
        plan=plan,
        model=MODEL.name,
        development={name:sha(RESULTS / name) for name in
                     ("dream_development.json", "DEVELOPMENT_AMENDMENT.md", "validation_lock.json")},
        upstream=sha(upstream),
        threads=16,
        meta_train={str(p.relative_to(meta_dir)): sha(p) for p in sorted(meta_dir.rglob("*")) if p.is_file()},
        gene=blob["gene"].tolist(),
        exposure=blob["training_ledger"],
        training={str(p.relative_to(CACHE)): sha(p) for p in sorted(CACHE.rglob("*")) if p.is_file()},
        evaluation="Original 7C-bis arena, layouts, outcome definitions and evaluator, with 7D-4 controls and planner",
        validation="860 metered interventions plus G0 persistence and 280 shadows, no additional exposure during planning or selection",
        receipt="1 formal evaluation, 2 separate 16-thread checkpoint replays",
    )
    with PROTOCOL.open("x") as out:
        json.dump(meta, out, indent=2, allow_nan=False)
    PROTOCOL.chmod(0o444)
    MODEL.chmod(0o444)
    print(PROTOCOL, sha(PROTOCOL), meta["sha256"], flush=True)


def run_benchmark(threads=16, load_models_path=None, out_json_path=None):
    assert threads == 16
    torch.set_num_threads(int(threads))
    start = time.monotonic()
    trained = load_models_path is None
    out_path = Path(out_json_path or (OUT if trained else REPLAY))
    assert out_path.parent.resolve() == RESULTS.resolve() and out_path.suffix == ".json"
    if out_path.exists():
        raise FileExistsError(out_path)
    path = MODEL if trained else Path(load_models_path)
    meta = json.loads(PROTOCOL.read_text())
    assert meta["sha256"] == sha(path) and sha(PLAN) == meta["plan"]
    assert meta["seeds"] == list(SEEDS) and meta["code"] == source_pins()
    assert sha(RESULTS / "upstream.before.json") == meta["upstream"]
    assert all(sha(RESULTS/name)==sig for name,sig in meta["development"].items())
    assert (MODEL.stat().st_mode | PROTOCOL.stat().st_mode) & 0o222 == 0
    if trained:
        assert out_path == OUT and path == MODEL
        with START.open("x") as f:
            json.dump(dict(time=time.time(), model=meta["sha256"], frozen=sha(PROTOCOL)), f)
        START.chmod(0o444)
    else:
        assert OUT.is_file() and json.loads(START.read_text())["frozen"] == sha(PROTOCOL)
    blob = safe(path)
    suite = materialize(blob)
    print("Frozen model", path, meta["sha256"], "thread count", torch.get_num_threads(), flush=True)
    with SubstepAudit() as tap:
        result, evaluation, sample = primary(suite)
        print("All six arms", result["overall_scoreboard"], flush=True)
        extra, diagnostic = extra_controls(suite, result)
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
        phase="Native Embodied Brain V4 Phase 7D-4",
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
        substeps=tap.receipt(effective.real_eval_episodes, effective.empty_hand_shadow_episodes),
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
    command = args.add_mutually_exclusive_group(required=True)
    command.add_argument("--load-models", type=Path)
    command.add_argument("--freeze-only", action="store_true")
    command.add_argument("--primary", action="store_true")
    args.add_argument("--out", type=Path)
    cfg = args.parse_args()
    if cfg.freeze_only:
        protect_rng(seal)
    else:
        protect_rng(run_benchmark, cfg.threads, cfg.load_models, cfg.out)


if __name__ == "__main__":
    main()

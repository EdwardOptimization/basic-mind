# Benchmark, Global Simulation Ledger, and Compute Specification

## 1. Unified Global Simulation Ledger (`GlobalSimLedger`)

Every Phase 6D simulator invocation passes through `developmental_v3.phase6d.v3_phase6d_ledger.GlobalSimLedger`, classifying every episode into five mutually exclusive buckets with `uncounted_probe_episodes == 0`:

| Benchmark / Training Archive | `nominal_fit` | `wm_pretrain` | `real_train` | `real_eval` | `empty_hand_shadow` | Shadow Max Ext. Force | Uncounted Probes |
|---|---:|---:|---:|---:|---:|---:|---:|
| **6D-1 Sealed 5-Seed Eval** (`v3_6d1_benchmark_results.json`) | 612 | 516 | 0 | 1,037 | 803 (`216,810` substeps) | **`0.0 N`** | **0** |
| **6D-2A Training** (`v3_6d2_training_provenance.json`, 2 seeds × 3 arms) | 204 (shared) | 0 | **3,130 / arm / seed** (`0` diff) | 0 | 0 | n/a | **0** |
| **6D-2B Training** (`v3_6d2_training_provenance.json`, 2 seeds × 4 arms) | shared | 0 | **2,870 / arm / seed** (`0` diff) | 0 | 0 | n/a | **0** |
| **6D-2 Sealed 5-Seed Eval** (`v3_6d2_benchmark_results.json`) | 510 | 0 | 0 | **2,020** (`780` 2A + `600` 2B + `400` prune + `240` Day-1) | 0 | n/a | **0** |
| **6A-bis Training & Eval** (`v3b_benchmark_results.json`, 2 seeds × 7 trained arms) | 510 (eval) + 414/seed shared setup | 0 | **62,421 / trained arm / seed** (+48 separate growth-verif eps across 24 events) | 12,438 across 10 seed-pairs (incl. 2,100 warmup) | 0 | n/a | see note* |

> \* **6A-bis ledger note**: In historical Phase 6A-bis, the `62,421` counted training budget is identical across all 7 trained arms per seed (`873,894` total), while growing arms additionally ran `48` separate growth-verification episodes (`6` per growing arm/seed) and each training seed ran `414` shared setup episodes (including 6 probe-source acquisitions). In Phase 6D, there are **`0` uncounted probes**: pruning diagnostics reuse counted elite histories with `0` extra physical rollouts, and 6D-1's `237` persistence-verification resets (`57 + 42 + 45 + 51 + 42` across seeds `8100..8104`, or `78 + 57 + 18 + 36 + 48` pooled by arm) are explicitly counted inside the `1,037 = 800 + 237` `real_eval` bucket.

## 2. Split Policy-Step Compute Accounting (`FlopCounterMode`)

Per-step PyTorch GEMM/einsum FLOPs are measured live via `torch.utils.flop_counter.FlopCounterMode` and reported **separately** from leading-order NumPy linear-algebra estimates (never conflated into a single "exact combined" total; search/shadow/sleep/training compute is reported separately via the episode ledger):

| Policy Configuration | Torch `act` GEMM FLOPs | Torch `feedback` GEMM FLOPs | **Total Traced Torch GEMM FLOPs / Step** | Separate Leading-Order NumPy Est. (`act` + `fb`) |
|---|---:|---:|---:|---:|
| **6D-1 `Phase6DTriadicAgent`** (`1b, 7f, 0s`) | 75,164 | 21,504 | **96,668** | 614 + 5,328 |
| **6D-2 4-DoF `Phase6D2Agent`** (`3b, 7f, 8s`, `1,832p`) | 77,632 | 21,504 | **99,136** | 614\* + 5,328 |
| **6D-2 5-DoF `Phase6D2Agent`** (`3b, 7f, 8s, +8/+1`, `2,120p`) | 78,208 | 21,504 | **99,712** | 614\* + 5,328 |

> \* The `614` analytic NumPy `act` template originates from `Phase6DTriadicAgent` (which includes oscillator/phase updates) and is retained in the archived 6D-2 JSON as a fixed leading-order analytic reference template for `Phase6D2Agent` (which omits oscillator work).

## 3. Safe Checkpoint Format & Bit-Exact Replay Commands

All **46** archived `.pt` checkpoints under `results/` are pure tensor/primitive state dictionaries verified with `torch.load(..., map_location="cpu", weights_only=True)` and SHA-256 checksummed in [results/SHA256SUMS.json](../results/SHA256SUMS.json).

### Exact 16-Thread Replay Commands (write only to `/tmp`, preserving checksummed `results/`)

```bash
# Replay 6D-1 (loads archived 31,627p GRU world model; matches 7,839 direct deterministic leaves in
# `--load-wm` mode; full WM refit without `--load-wm` reconciles all 7,849/7,849 archive leaves):
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python -B -m developmental_v3.phase6d.run_phase6d1_benchmark \
  --load-wm results/developmental_v3/phase6d/v3_6d1_world_model.pt --out-dir /tmp/replay_6d1 --threads 16

# Replay 6D-2 (matches all 7,139/7,139 deterministic leaves without overwriting results/):
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python -B -m developmental_v3.phase6d.run_phase6d2_benchmark \
  --ckpt-dir results/developmental_v3/phase6d --out-json /tmp/replay_6d2.json --threads 16

# Replay 6A-bis (writes only to /tmp/replay_v3b.json):
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python -B -m developmental_v3.run_v3b_benchmark \
  --out-json /tmp/replay_v3b.json --threads 16

# Replay V2.6 (verified 712/712 non-timing numeric fields on seed 8100 at 16 threads):
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python -B -m embodied_v2.run_v2_benchmark \
  --ckpt results/embodied_v2/v26_recurrent_neuromod.pt --out /tmp/replay_v26.json --threads 16
```

> **Thread-count provenance note**: Phase 6D-2 training (`v3_phase6d2_trainer.py`) was executed with `--threads 1` (`nominal_fit_threads: 1` recorded in `v3_6d2_training_provenance.json`, 12 forked 1-thread ES candidate workers) and reproduced all `30/30` checkpoint `state_dict`s bit-for-bit; Phase 6D-1 and Phase 6D-2 evaluation benchmarks were executed at `--threads 16`.

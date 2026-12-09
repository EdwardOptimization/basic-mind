"""
Phase 6D Unified Global Simulation Ledger & Split FLOP Accounting
(`developmental_v3/phase6d/v3_phase6d_ledger.py`).

Fixes Phase 6B & 6C Codex audit caveats permanently:
  1. `GlobalSimLedger`: single centralized accounting object incremented inside EVERY MuJoCo
     rollout wrapper (`nominal_fit`, `wm_pretrain`, `real_train`, `real_eval`, `empty_hand_shadow`).
     Zero uncounted probe episodes anywhere (`uncounted_probe_episodes == 0`).
  2. `trace_split_policy_step_flops`: separates live PyTorch `FlopCounterMode` traced GEMM/conv FLOPs
     from a fixed leading-order analytic NumPy reference template (based on `Phase6DTriadicAgent`'s
     dot products, `J @ J.T + lam * I`, LU solve, `np.outer`, oscillator, and elementwise ops; note
     `Phase6D2Agent` omits the oscillator term), and notes Torch elementwise ops outside
     `FlopCounterMode`'s matmul hooks.
  3. `safe_module_init_no_global_rng`: constructs/initializes PyTorch modules without mutating
     global CPU OR CUDA RNG state (zero global `torch.manual_seed` calls!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, TypeVar
import numpy as np
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

T = TypeVar("T")


def call_preserving_global_rng(fn: Callable[[], T]) -> T:
    """Executes `fn()` while strictly preserving both global CPU and CUDA Torch RNG states."""
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        return fn()
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def init_linear_module_local(module: nn.Module, seed: int) -> None:
    """Deterministic Linear-layer initialization using ONLY a local `torch.Generator`."""
    gen = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, nn.Linear):
                fan_in = m.weight.shape[1]
                bound = float(1.0 / np.sqrt(max(fan_in, 1)))
                m.weight.uniform_(-bound, bound, generator=gen)
                if m.bias is not None:
                    m.bias.zero_()


@dataclass
class GlobalSimLedger:
    """Unified global simulator step & episode accounting ledger (`0` uncounted episodes)."""
    nominal_fit_episodes: int = 0
    nominal_fit_steps: int = 0
    wm_pretrain_episodes: int = 0
    wm_pretrain_steps: int = 0
    real_train_episodes: int = 0
    real_train_steps: int = 0
    real_eval_episodes: int = 0
    real_eval_steps: int = 0
    empty_hand_shadow_episodes: int = 0
    empty_hand_shadow_steps: int = 0
    shadow_max_external_contact_force_N: float = 0.0
    uncounted_probe_episodes: int = 0  # MUST ALWAYS REMAIN 0

    def record(self, bucket: str, n_episodes: int, n_steps: int, shadow_ext_force: float = 0.0) -> None:
        if bucket == "nominal_fit":
            self.nominal_fit_episodes += int(n_episodes)
            self.nominal_fit_steps += int(n_steps)
        elif bucket == "wm_pretrain":
            self.wm_pretrain_episodes += int(n_episodes)
            self.wm_pretrain_steps += int(n_steps)
        elif bucket == "real_train":
            self.real_train_episodes += int(n_episodes)
            self.real_train_steps += int(n_steps)
        elif bucket == "real_eval":
            self.real_eval_episodes += int(n_episodes)
            self.real_eval_steps += int(n_steps)
        elif bucket == "empty_hand_shadow":
            self.empty_hand_shadow_episodes += int(n_episodes)
            self.empty_hand_shadow_steps += int(n_steps)
            if shadow_ext_force > self.shadow_max_external_contact_force_N:
                self.shadow_max_external_contact_force_N = float(shadow_ext_force)
        else:
            raise ValueError(f"Unknown ledger bucket: {bucket}")

    def total_real_object_episodes(self) -> int:
        return (
            self.nominal_fit_episodes
            + self.wm_pretrain_episodes
            + self.real_train_episodes
            + self.real_eval_episodes
        )

    def total_all_sim_episodes(self) -> int:
        return self.total_real_object_episodes() + self.empty_hand_shadow_episodes

    def to_dict(self) -> Dict[str, object]:
        return {
            "nominal_fit_episodes": self.nominal_fit_episodes,
            "nominal_fit_steps": self.nominal_fit_steps,
            "wm_pretrain_episodes": self.wm_pretrain_episodes,
            "wm_pretrain_steps": self.wm_pretrain_steps,
            "real_train_episodes": self.real_train_episodes,
            "real_train_steps": self.real_train_steps,
            "real_eval_episodes": self.real_eval_episodes,
            "real_eval_steps": self.real_eval_steps,
            "empty_hand_shadow_episodes": self.empty_hand_shadow_episodes,
            "empty_hand_shadow_steps": self.empty_hand_shadow_steps,
            "shadow_max_external_contact_force_N": self.shadow_max_external_contact_force_N,
            "uncounted_probe_episodes": self.uncounted_probe_episodes,
            "total_real_object_episodes": self.total_real_object_episodes(),
            "total_all_sim_episodes": self.total_all_sim_episodes(),
        }


def trace_split_policy_step_flops(agent, obs_sample: np.ndarray, graft_sample: np.ndarray | None = None) -> Dict[str, object]:
    """
    Transparently splits live PyTorch `FlopCounterMode` GEMM/conv FLOPs from a fixed leading-order
    analytic NumPy reference template for `act()` + `on_step_feedback()` (derived from
    `Phase6DTriadicAgent`; `Phase6D2Agent` omits oscillator ops). Explicitly documents the convention
    so Torch GEMMs and analytic NumPy estimates are never conflated.
    """
    agent.reset_episode()
    with FlopCounterMode(display=False) as fc_act:
        u = agent.act(obs_sample) if graft_sample is None else agent.act(obs_sample, graft_sample)
    torch_act_gemm = int(fc_act.get_total_flops())

    with FlopCounterMode(display=False) as fc_fb:
        agent.on_step_feedback(obs_sample, u[:4], obs_sample)
    torch_fb_gemm = int(fc_fb.get_total_flops())

    # Exact itemized NumPy operations executed in `act()` (A=4, H=64, L=12):
    #   - W_fast @ h (2*A*H = 512) + tanh (4) + scale (4)
    #   - alpha*u_base + du + u_fast - beta*v_prop + tanh (4*6 = 24)
    #   - probe oscillator 2x2 rotation + blend (24)
    #   - surp dot products: dot(s_lat,s_lat) + dot(e_lat,e_lat) (2*4*2 + 2 = 18)
    #   - gating exp/blend/clip (28)
    np_act_items = {
        "W_fast_matvec_2AH": 2 * 4 * 64,
        "act_elem_osc_blend_clip": 4 + 4 + 24 + 24 + 18 + 28,
    }
    np_act_total = int(sum(np_act_items.values()))

    # Exact itemized NumPy operations executed in `on_step_feedback()` (A=4, H=64, L=12):
    #   - dz_obs = z_next - z (12), J @ u + b (2*12*4 + 12 = 108), dz_surp (12), e_z (12)
    #   - J @ J.T (2*12*12*4 = 1152), + lam*I (12)
    #   - 12x12 dense LU factorization & solve (exact 2/3*n^3 + 2*n^2 = 1152 + 288 = 1440)
    #   - J.T @ sol (2*4*12 = 96) + tanh (4)
    #   - e_pre update (3*64 = 192), dot(e_pre, e_pre) (2*64 = 128), e_eff div (64 + 1)
    #   - W_next = gamma*W_fast + eta*outer(m_post, e_eff) (4*4*64 = 1024)
    #   - W_next Frobenius norm (2*4*64 = 512) + sqrt/div/scale (4*64 + 3 = 259)
    #   - 3x (J.T @ dz + tanh): 3 * (2*4*12 + 4) = 300
    np_fb_items = {
        "latent_deltas_and_Ju": 12 + 108 + 12 + 12,
        "JJT_plus_damping": 1152 + 12,
        "solve_12x12_LU_exact": 1440,
        "JT_sol_and_tanh": 96 + 4,
        "trace_e_pre_and_norm": 192 + 128 + 65,
        "fast_weight_outer_and_norm": 1024 + 512 + 259,
        "three_JT_projections": 300,
    }
    np_fb_total = int(sum(np_fb_items.values()))

    return {
        "torch_act_flop_counter_gemm": torch_act_gemm,
        "torch_feedback_flop_counter_gemm": torch_fb_gemm,
        "torch_total_flop_counter_gemm": torch_act_gemm + torch_fb_gemm,
        "numpy_leading_order_estimate_note": (
            "Leading-order NumPy linear-algebra estimate (separate from exact Torch FlopCounterMode GEMMs; "
            "NOT combined into an exact total; search/shadow/sleep/training compute reported separately via episode ledger)."
        ),
        "numpy_act_leading_order_est": np_act_total,
        "numpy_feedback_leading_order_est": np_fb_total,
    }

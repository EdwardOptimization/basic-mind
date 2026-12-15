"""
Phase 7C-bis Unified Global Simulation Ledger, Zero-Global-RNG Helpers & Exact Dynamic FLOP Accounting
(`native_embodied_brain_v4/phase7c_bis/v4_7cbis_ledger.py`).

Upgrades over Phase 7C:
  1. `GlobalSimLedger` explicitly tracks shared frozen vision pretraining (`blind_vision_pretrain`),
     Suite-C WM/prior pretraining (`suite_c_wm_pretrain`), per-arm training (`train:<arm>`),
     `real_eval`, and `empty_hand_shadow` so total policy-relevant exposure parity
     (`VLA == Brain`) is auditable to the exact episode and step.
  2. `init_module_local` initializes every parameter tensor using a local CPU `torch.Generator`
     (zero ambient CPU/CUDA RNG consumption or dependence).
  3. `trace_split_policy_step_flops` counts EVERY NumPy linear-algebra and array-scaling op
     dynamically from runtime shapes (including the `A*H` outer-product scaling & clip ops,
     and dynamic `len(u)` for VLA — zero magic literals!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, TypeVar
import numpy as np
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

T = TypeVar("T")


def fmt_ratio_pct(num: int, den: int) -> str:
    """Formats `num/den` cleanly, emitting `'N/A'` when `den == 0`."""
    if int(den) <= 0:
        return "0/0 (N/A)"
    return f"{int(num)}/{int(den)} ({100.0 * float(num) / float(den):.1f}%)"


def call_preserving_global_rng(fn: Callable[[], T]) -> T:
    """Executes `fn()` while saving and restoring global CPU + initialized CUDA Torch RNG states."""
    cpu_state = torch.random.get_rng_state()
    cuda_init = torch.cuda.is_available() and torch.cuda.is_initialized()
    cuda_states = torch.cuda.get_rng_state_all() if cuda_init else None
    try:
        return fn()
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def init_module_local(module: nn.Module, seed: int) -> None:
    """Deterministically initializes Linear/Conv2d/LayerNorm/GRU parameters using a local CPU `torch.Generator`."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                fan_in = m.weight.shape[1] * (int(np.prod(m.weight.shape[2:])) if m.weight.ndim > 2 else 1)
                bound = float((1.0 / max(1, fan_in)) ** 0.5)
                w_cpu = torch.empty(m.weight.shape, dtype=m.weight.dtype).uniform_(-bound, bound, generator=gen)
                m.weight.copy_(w_cpu.to(m.weight.device))
                if m.bias is not None:
                    b_cpu = torch.empty(m.bias.shape, dtype=m.bias.dtype).uniform_(-bound, bound, generator=gen)
                    m.bias.copy_(b_cpu.to(m.bias.device))
            elif isinstance(m, nn.LayerNorm):
                if m.weight is not None:
                    m.weight.fill_(1.0)
                if m.bias is not None:
                    m.bias.zero_()
            elif isinstance(m, (nn.GRU, nn.GRUCell)):
                for name, p in m.named_parameters(recurse=False):
                    if "weight" in name:
                        bound = float((1.0 / max(1, p.shape[-1])) ** 0.5)
                        w_cpu = torch.empty(p.shape, dtype=p.dtype).uniform_(-bound, bound, generator=gen)
                        p.copy_(w_cpu.to(p.device))
                    elif "bias" in name:
                        p.zero_()


@dataclass
class GlobalSimLedger:
    """Single source of truth for EVERY physical & empty-hand MuJoCo rollout in Phase 7C-bis."""
    blind_vision_pretrain_episodes: int = 0
    blind_vision_pretrain_steps: int = 0
    suite_c_wm_pretrain_episodes: int = 0
    suite_c_wm_pretrain_steps: int = 0
    arm_train_episodes: Dict[str, int] = None  # type: ignore[assignment]
    arm_train_steps: Dict[str, int] = None     # type: ignore[assignment]
    real_eval_episodes: int = 0
    real_eval_steps: int = 0
    empty_hand_shadow_episodes: int = 0
    empty_hand_shadow_steps: int = 0
    shadow_max_external_contact_force_N: float = 0.0
    uncounted_probe_episodes: int = 0

    def __post_init__(self) -> None:
        if self.arm_train_episodes is None:
            self.arm_train_episodes = {}
        if self.arm_train_steps is None:
            self.arm_train_steps = {}

    def record(self, category: str, steps: int, shadow_max_force_N: float = 0.0) -> None:
        s = int(steps)
        if category == "blind_vision_pretrain":
            self.blind_vision_pretrain_episodes += 1
            self.blind_vision_pretrain_steps += s
        elif category == "suite_c_wm_pretrain":
            self.suite_c_wm_pretrain_episodes += 1
            self.suite_c_wm_pretrain_steps += s
        elif category.startswith("train:"):
            arm = category.split(":", 1)[1]
            self.arm_train_episodes[arm] = self.arm_train_episodes.get(arm, 0) + 1
            self.arm_train_steps[arm] = self.arm_train_steps.get(arm, 0) + s
        elif category == "real_eval":
            self.real_eval_episodes += 1
            self.real_eval_steps += s
        elif category == "empty_hand_shadow":
            self.empty_hand_shadow_episodes += 1
            self.empty_hand_shadow_steps += s
            self.shadow_max_external_contact_force_N = max(
                self.shadow_max_external_contact_force_N, float(shadow_max_force_N)
            )
            if float(shadow_max_force_N) != 0.0:
                raise AssertionError(
                    f"Empty-hand shadow contact violation: max_force={shadow_max_force_N} N != 0.0 N"
                )
        else:
            raise ValueError(f"Unknown GlobalSimLedger category: {category!r}")

    def total_train_episodes(self) -> int:
        return int(sum(self.arm_train_episodes.values()))

    def total_real_object_episodes(self) -> int:
        return (
            self.blind_vision_pretrain_episodes
            + self.suite_c_wm_pretrain_episodes
            + self.total_train_episodes()
            + self.real_eval_episodes
        )

    def total_all_sim_episodes(self) -> int:
        return self.total_real_object_episodes() + self.empty_hand_shadow_episodes

    def policy_exposure_by_arm(self) -> Dict[str, int]:
        """
        Total policy-relevant physical training episodes seen by each optimized arm
        (excluding the frozen 5-senses visual trunk shared identically by all 6 arms).
        Developmental arms see `train:<arm> + suite_c_wm_pretrain`; VLA sees `train:VLA`
        which includes its symmetric Suite-C training budget!
        """
        out: Dict[str, int] = {}
        for arm, eps in self.arm_train_episodes.items():
            if arm == "Static_ActionChunk_VLA_Baseline":
                out[arm] = int(eps)
            else:
                out[arm] = int(eps) + int(self.suite_c_wm_pretrain_episodes)
        return out

    def to_dict(self) -> Dict[str, object]:
        return {
            "blind_vision_pretrain_episodes": self.blind_vision_pretrain_episodes,
            "blind_vision_pretrain_steps": self.blind_vision_pretrain_steps,
            "suite_c_wm_pretrain_episodes": self.suite_c_wm_pretrain_episodes,
            "suite_c_wm_pretrain_steps": self.suite_c_wm_pretrain_steps,
            "arm_train_episodes": dict(self.arm_train_episodes),
            "arm_train_steps": dict(self.arm_train_steps),
            "policy_exposure_by_arm": self.policy_exposure_by_arm(),
            "real_eval_episodes": self.real_eval_episodes,
            "real_eval_steps": self.real_eval_steps,
            "empty_hand_shadow_episodes": self.empty_hand_shadow_episodes,
            "empty_hand_shadow_steps": self.empty_hand_shadow_steps,
            "shadow_max_external_contact_force_N": float(self.shadow_max_external_contact_force_N),
            "uncounted_probe_episodes": self.uncounted_probe_episodes,
            "total_real_object_episodes": self.total_real_object_episodes(),
            "total_all_sim_episodes": self.total_all_sim_episodes(),
        }


def trace_split_policy_step_flops(agent, obs_sample: np.ndarray) -> Dict[str, object]:
    """
    Splits live PyTorch `FlopCounterMode` GEMM/conv FLOPs from exact dynamic NumPy array-op
    counts for `act()` and `on_step_feedback()`. Zero hardcoded magic literals!
    """
    agent.reset_episode()
    with FlopCounterMode(display=False) as fc_act:
        u = agent.act(obs_sample)
    torch_act_gemm_conv = int(fc_act.get_total_flops())

    torch_fb_gemm_conv = 0
    if hasattr(agent, "on_step_feedback"):
        with FlopCounterMode(display=False) as fc_fb:
            agent.on_step_feedback(obs_sample, u, obs_sample)
        torch_fb_gemm_conv = int(fc_fb.get_total_flops())

    a_dim = int(np.asarray(u).size)
    is_vla = not hasattr(agent, "W_fast")
    if is_vla:
        # VLA NumPy step ops: clip returned `a_dim`-vector to [-1, 1] (`a_dim` comparisons/clips).
        numpy_act_est = a_dim
        numpy_fb_est = 0
    else:
        a_dim = int(agent.W_fast.shape[0])
        h_dim = int(agent.W_fast.shape[1])
        d_pt = int(agent._w_e_proj.shape[1])
        # act(): W_fast @ h (2*A*H) + (u_blend + u_fast) (A) + clip(u, -1, 1) (A)
        numpy_act_est = 2 * a_dim * h_dim + 2 * a_dim
        # on_step_feedback():
        #   e_pred = obs_next[:D] - last_pred (D)
        #   norm(e_pred) (2*D)
        #   e_act = _w_e_proj @ e_pred (2*A*D)
        #   outer(e_act, last_h) (A*H)
        #   (fast_lr * mod) * outer (A*H)
        #   fast_decay * W_fast (A*H)
        #   W_fast + delta (A*H)
        #   clip(W_fast, -0.35, 0.35) (A*H)
        numpy_fb_est = 3 * d_pt + 2 * a_dim * d_pt + 5 * a_dim * h_dim

    return {
        "torch_act_gemm_conv_flops": torch_act_gemm_conv,
        "torch_feedback_gemm_conv_flops": torch_fb_gemm_conv,
        "torch_total_gemm_conv_flops_per_step": torch_act_gemm_conv + torch_fb_gemm_conv,
        "numpy_act_dynamic_est_flops": numpy_act_est,
        "numpy_feedback_dynamic_est_flops": numpy_fb_est,
        "numpy_total_dynamic_est_flops_per_step": numpy_act_est + numpy_fb_est,
        "accounting_note": (
            "PyTorch GEMM/conv FLOPs traced live via torch.utils.flop_counter.FlopCounterMode; "
            "NumPy linear-algebra & array-scaling ops computed dynamically from runtime shapes "
            "(excluding unhooked Torch elementwise activations)."
        ),
    }

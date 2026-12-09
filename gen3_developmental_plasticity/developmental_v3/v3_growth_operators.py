"""
Phase 6A (V3): Open Pluggable Sleep-Window Morphogenesis Operators (`v3_growth_operators.py`).

Every GrowthOperator implements a mathematically exact function-preserving structural morphism
(`Ban 6d: max |u_after - u_before| <= 1e-6` before sleep dream alignment) plus a per-parameter
biological stiffness mask protecting mature circuits while granting full plasticity to new capacity.

Implemented Operators (open for future Phase 6B/6C extensions):
  1. `WidthMitosisOperator`: Conflict-driven modular branch splitting (`K -> K + 1`, `-ln(2)` router shift).
  2. `SlowHierarchyStackOperator`: Multi-timescale slow cortex stacking (`H_slow -> H_slow + dH`, zero output init).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import math
import numpy as np
import torch


class GrowthOperator:
    """Open pluggable interface for offline sleep-window function-preserving structural morphogenesis."""

    name: str = "base"

    def apply(self, core, info: Optional[Dict[str, object]] = None) -> Tuple[object, np.ndarray]:
        raise NotImplementedError


class WidthMitosisOperator(GrowthOperator):
    """
    Operator 1 (Width Mitosis): Exact function-preserving conflict-driven branch splitting (`K -> K + 1`).
    Clones highest-conflict parent branch `k*` and shifts both parent and daughter router biases by `-ln(2)`
    so `g_{k*} + g_new == g_old` and `max |u_after - u_before| == 0.0 <= 1e-6` before sleep specialization.
    """

    name = "width_mitosis"

    def __init__(self, parent_stiff: float = 0.25) -> None:
        self.parent_stiff = float(parent_stiff)

    def apply(self, core, info: Optional[Dict[str, object]] = None) -> Tuple[object, np.ndarray]:
        cls = type(core)
        k_star = int((info or {}).get("split_branch_idx", core.n_branches - 1)) % core.n_branches
        grown = cls(n_branches=core.n_branches + 1, h_fast=core.h_fast, h_slow=core.h_slow)
        ln2 = math.log(2.0)
        with torch.no_grad():
            grown.router_w[: core.n_branches].copy_(core.router_w)
            grown.router_w[core.n_branches].copy_(core.router_w[k_star])
            grown.router_b[: core.n_branches].copy_(core.router_b)
            grown.router_b[k_star] -= ln2
            grown.router_b[core.n_branches] = core.router_b[k_star] - ln2
            for attr in ("w_in_f", "b_in_f", "w_rec_f", "tau_fast", "w_out_f", "b_out_f"):
                src, dst = getattr(core, attr), getattr(grown, attr)
                dst[: core.n_branches].copy_(src)
                dst[core.n_branches].copy_(src[k_star])
            for attr in ("w_in_s", "b_in_s", "w_rec_s", "tau_slow", "w_out_s"):
                getattr(grown, attr).copy_(getattr(core, attr))

        masks = []
        for pname, p in grown.named_parameters():
            m = np.full(p.shape, self.parent_stiff, dtype=np.float64)
            if pname in ("router_w", "router_b"):
                m[:] = 1.0
            elif pname in ("w_in_f", "b_in_f", "w_rec_f", "tau_fast", "w_out_f", "b_out_f"):
                m[core.n_branches] = 1.0
            else:
                m[:] = 0.5
            masks.append(m.ravel())
        return grown, np.concatenate(masks)


class SlowHierarchyStackOperator(GrowthOperator):
    """
    Operator 2 (Depth / Multi-Timescale Hierarchy Stacking): Exact function-preserving slow cortex expansion
    (`H_slow -> H_slow + delta_h`, `tau_slow` in ~150-600 ms) with zero-initialized new output columns
    (`w_out_s[:, old:] = 0.0`) so `max |u_after - u_before| == 0.0 <= 1e-6`.
    """

    name = "slow_hierarchy_stack"

    def __init__(self, delta_h: int = 8, fast_stiff: float = 0.25, init_seed: int = 101) -> None:
        self.delta_h = int(delta_h)
        self.fast_stiff = float(fast_stiff)
        self.init_seed = int(init_seed)

    def apply(self, core, info: Optional[Dict[str, object]] = None) -> Tuple[object, np.ndarray]:
        cls = type(core)
        old_hs = core.h_slow
        new_hs = old_hs + self.delta_h
        gen = torch.Generator().manual_seed(self.init_seed + int((info or {}).get("stage_id", 0)) * 31)
        grown = cls(n_branches=core.n_branches, h_fast=core.h_fast, h_slow=new_hs)
        with torch.no_grad():
            for attr in ("router_w", "router_b", "w_in_f", "b_in_f", "w_rec_f", "tau_fast", "w_out_f", "b_out_f"):
                getattr(grown, attr).copy_(getattr(core, attr))
            grown.w_in_s.normal_(0.0, 0.08, generator=gen)
            grown.b_in_s.zero_()
            grown.w_rec_s.normal_(0.0, 0.25, generator=gen)
            grown.tau_slow.copy_(torch.linspace(-3.8, -2.2, new_hs))
            grown.w_out_s.zero_()
            if old_hs > 0:
                grown.w_in_s[:old_hs].copy_(core.w_in_s)
                grown.b_in_s[:old_hs].copy_(core.b_in_s)
                grown.w_rec_s[:old_hs, :old_hs].copy_(core.w_rec_s)
                grown.w_rec_s[:old_hs, old_hs:].zero_()
                grown.tau_slow[:old_hs].copy_(core.tau_slow)
                grown.w_out_s[:, :old_hs].copy_(core.w_out_s)

        masks = []
        for pname, p in grown.named_parameters():
            m = np.full(p.shape, self.fast_stiff, dtype=np.float64)
            if pname in ("w_in_s", "b_in_s", "tau_slow"):
                m[old_hs:] = 1.0
            elif pname == "w_rec_s":
                m[old_hs:, :] = 1.0
                m[:old_hs, old_hs:] = 0.6
            elif pname == "w_out_s":
                m[:, old_hs:] = 1.0
            masks.append(m.ravel())
        return grown, np.concatenate(masks)

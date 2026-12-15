"""
Phase 7C-bis Static Action-Chunk VLA Baseline (`Static_ActionChunk_VLA_Baseline`)
(`native_embodied_brain_v4/phase7c_bis/v4_7cbis_vla_baseline.py`).

Symmetry guarantees:
  - Uses the EXACT SAME bit-exact frozen `conv1 + conv2` five-senses spatial trunk as all
    developmental brain arms (`torch.equal` verified in pytest!).
  - Uses the EXACT SAME `<= 128`-parameter postnatal calibration adapter.
  - Receives 100% EQUAL total policy-relevant physical training exposure (including symmetric
    Suite-C training episodes equal to the brain's Suite-C WM/prior budget!).
  - Predicts an open-loop K=8 action chunk from single-frame observation (no slow recurrent
    memory, no 15 ms tactile fast weights, no test-time dreaming).
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import ACT_DIM, INTENT_DIM, PROP_DIM, TACT_DIM
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import call_preserving_global_rng, init_module_local
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import SpatialVision24x24Encoder, VIS_LATENT_DIM


class StaticActionChunkVLA7CBis(nn.Module):
    """Static Action-Chunk VLA (`K=8`) sharing the bit-exact frozen five-senses visual trunk."""

    def __init__(
        self,
        vision_encoder: SpatialVision24x24Encoder,
        chunk_len: int = 8,
        hidden_dim: int = 128,
        seed: int = 7501,
    ) -> None:
        super().__init__()
        self.vision_encoder = vision_encoder
        self.chunk_len = int(chunk_len)
        in_dim = PROP_DIM + TACT_DIM + INTENT_DIM + VIS_LATENT_DIM  # 42
        self.in_ln = call_preserving_global_rng(lambda: nn.LayerNorm(in_dim))
        self.fc1 = call_preserving_global_rng(lambda: nn.Linear(in_dim, hidden_dim))
        self.fc2 = call_preserving_global_rng(lambda: nn.Linear(hidden_dim, hidden_dim))
        self.head = call_preserving_global_rng(lambda: nn.Linear(hidden_dim, self.chunk_len * ACT_DIM))
        init_module_local(self.in_ln, seed + 1)
        init_module_local(self.fc1, seed + 2)
        init_module_local(self.fc2, seed + 3)
        init_module_local(self.head, seed + 4)

        self._chunk_buf: Optional[np.ndarray] = None
        self._chunk_idx: int = 0

    def reset_episode(self) -> None:
        self._chunk_buf = None
        self._chunk_idx = 0

    def predict_chunk(self, obs_batch: torch.Tensor) -> torch.Tensor:
        """Differentiable forward pass `[B, 2330] -> [B, K, 4]`."""
        pt = obs_batch[:, : PROP_DIM + TACT_DIM]
        intent = obs_batch[:, PROP_DIM + TACT_DIM : PROP_DIM + TACT_DIM + INTENT_DIM]
        rgbd = obs_batch[:, PROP_DIM + TACT_DIM + INTENT_DIM :]
        z_v = self.vision_encoder.encode_features(rgbd, intent)
        x = self.in_ln(torch.cat([pt, intent, z_v], dim=-1))
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return torch.tanh(self.head(h)).reshape(-1, self.chunk_len, ACT_DIM)

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self._chunk_buf is None or self._chunk_idx >= self.chunk_len:
            with torch.no_grad():
                o = torch.from_numpy(np.asarray(obs, dtype=np.float32))
                pt = o[: PROP_DIM + TACT_DIM]
                intent = o[PROP_DIM + TACT_DIM : PROP_DIM + TACT_DIM + INTENT_DIM]
                rgbd = o[PROP_DIM + TACT_DIM + INTENT_DIM :]
                z_v = self.vision_encoder.encode_single(rgbd, intent)
                x = self.in_ln(torch.cat([pt, intent, z_v], dim=-1).unsqueeze(0))
                h = F.silu(self.fc1(x))
                h = F.silu(self.fc2(h))
                chk = torch.tanh(self.head(h)).reshape(self.chunk_len, ACT_DIM).cpu().numpy()
            self._chunk_buf = chk.astype(np.float32)
            self._chunk_idx = 0
        u = self._chunk_buf[self._chunk_idx]
        self._chunk_idx += 1
        return np.clip(u, -1.0, 1.0).astype(np.float32)

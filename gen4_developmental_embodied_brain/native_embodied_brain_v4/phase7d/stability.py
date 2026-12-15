"""Offline perturbation check with an identified tangent response, using only recorded sequences.

This is a diagnostic of imitation drift. No additional physical interactions, no metric
from the arena and no claim that a linearized free-motion model predicts contact outcomes.
"""

import argparse

import numpy as np
import torch
from .collect import CACHE, FULL, FLAT, UNC, read_experience
from .v4_7d1_trainer import unpack_brain
from .v4_7d1_brain_agent import local_response


def identify(x, u):
    coefs = []
    for i in range(3):
        v = np.stack([x[:, :, i], x[:, :, 5 + i], u[..., i], np.ones_like(u[..., i])], -1)
        y = x[:, 1:, [i, 5 + i]]
        g = np.sum(x[:, :-1, 10:12], axis=-1) < 0.01
        a = v[:, :-1][g].astype(float)
        b = y[g].astype(float)
        weights = np.ones((len(a), 1))
        for k in range(4):
            mat = np.linalg.lstsq(a * weights, b * weights, rcond=None)[0]
            weights = 1 / np.sqrt(1 + np.linalg.norm(a @ mat - b, axis=-1, keepdims=True) ** 2 / 0.0004)
        coefs.append(mat[:3])
    return np.float32(coefs)


@torch.no_grad()
def check(ag, records, name):
    pt = np.stack([o.obs_seq[:, :26] for o in records])
    act = np.stack([o.act_seq for o in records])
    camera = np.stack([o.obs_seq[:, 26:] for o in records])
    mat = identify(pt, act)
    n = len(pt)
    dev = np.zeros((n, 3, 2), np.float32)
    offsets = np.zeros((n, 4), np.float32)
    w = np.zeros((n, *ag.W_fast.shape), np.float32)
    h = torch.zeros(n, 48)
    s = torch.zeros_like(h)
    us, vs = [], []
    x = pt[:, 0].copy()
    for t in range(120):
        cue = torch.tensor(x[:, 22:26])
        z = ag.vision_encoder.encode_features(torch.tensor(camera[:, t]), cue)
        xt = torch.cat([torch.tensor(x), z], -1)
        a, h, s, g, _ = ag.core.step(xt, xt[:, 10:22], h, s, torch.zeros((n, 1)))
        y = (torch.tanh(a) * g).numpy() + offsets + (w @ h.numpy()[:, :, None])[..., 0]
        y = np.clip(y, -1.0, 1.0)
        us.append(y.copy())
        vs.append(x[:, :3].copy())
        du = y[:, :3] - act[:, t, :3]
        delta = np.concatenate([dev, du[..., None]], -1)
        dev = np.einsum("bij,ijk->bik", delta, mat)
        xn = pt[:, min(119, t + 1)].copy()
        xn[:, :3] += dev[:, :, 0]
        xn[:, 5:8] += dev[:, :, 1]
        w, offsets = local_response(x, y, xn, h.numpy(), w, offsets, ag.fast_lr, ag.fast_decay)
        x = xn
    pred = np.stack(us, 1)
    print(name, "Jacobian", mat.round(3).tolist())
    print("t, target, output, abs error")
    print(np.c_[np.arange(120), act.mean(0), pred.mean(0), abs(act - pred).mean(0)][::8].round(3))
    print("p95 abs change", np.quantile(abs(act - pred), 0.95, axis=0).max(0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default=FULL, choices=[FULL, FLAT, UNC])
    p.add_argument("--path", type=str, default="")
    args = p.parse_args()
    agent = unpack_brain(
        torch.load(args.path or CACHE / args.arm / "first_sleep.pt", weights_only=True)["agent"]
    )
    for name in ("multi", "relay"):
        batch = read_experience(CACHE / args.arm / (name + ".npz"))
        elite = [o for o in batch if o.ep_reward > 8]
        check(agent, elite[:: max(1, len(elite) // 80)], name)

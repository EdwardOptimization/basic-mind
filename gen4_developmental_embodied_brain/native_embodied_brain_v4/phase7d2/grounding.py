"""Training-only eye/hand grounding by motor equivariance.

Estimate a short reach in proprioceptive units from successful hand contact. A
chroma codebook comes entirely from the frequency of camera samples conditional
on infant intent. Pixel translations, reflections and hue permutations make
additional offline examples for the first two *motor* channels. The deployed
policy receives the fixed 16-dimensional encoder output, never these images,
codebooks, camera moments or any training example.
"""

from __future__ import annotations

import numpy as np
import torch


def photo_arrays(records):
    frames = np.stack([o.obs_seq[0, 26:] for o in records]).reshape(-1, 24, 24, 4)
    cue = np.stack([o.obs_seq[0, 22:26] for o in records])
    return frames, cue


def pigments(infant):
    frame, cue = photo_arrays(infant)
    codes = []
    for col in range(cue.shape[1]):
        rgb = frame[cue[:, col] > 0.5, :, :, :3].reshape(-1, 3)
        colors, count = np.unique(rgb[np.ptp(rgb, axis=1) > 0.2], axis=0, return_counts=True)
        codes.append(colors[count.argmax()])
    return np.array(codes)


def silhouettes(img, codes):
    # Offline co-occurrence on native ray samples. No object IDs or camera extrinsics.
    return np.stack([np.sum((img[..., :3] - k) ** 2, -1) < 1e-6 for k in codes], -1)


def moments(frame, mask):
    weight = mask.astype(np.float32)
    weight /= weight.sum((1, 2), keepdims=True).clip(min=1)
    grid = np.arange(frame.shape[1], dtype=np.float32) - (frame.shape[1] - 1) / 2
    rays = frame[..., 3] * weight
    return np.stack(
        (
            np.ones(len(frame)),
            rays.sum((1, 2)),
            (rays * grid).sum((1, 2)),
            (rays * grid[:, None]).sum((1, 2)),
        ),
        axis=1,
    )


def ground(infant, multi):
    """Robust population fit. Match imaged color to proprioception at initial contact."""
    palette = pigments(infant)
    kept = [o for o in infant + multi if o.ep_reward >= 4]
    frame, cue = photo_arrays(kept)
    masks = silhouettes(frame, palette)
    basis = moments(frame, (masks * cue[:, None, None, :]).sum(-1))
    p = np.stack([o.obs_seq[:, :22] for o in kept])
    a = np.stack([o.act_seq for o in kept])
    contact = np.sum(p[:, :, 10:12], axis=2)
    t = np.argmax(contact > 0.005, axis=1)
    # Position before a unilateral finger strike can start dragging the held object.
    pose = p[np.arange(len(p)), (t - 2).clip(min=0), :2]
    w = (t > 0).astype(float)
    # Balance visually distinct clusters. Equal hues at identical ray supports share mass.
    _, inv, counts = np.unique(
        np.c_[cue, np.round(basis[:, 1:], 2)], return_inverse=True, return_counts=True, axis=0
    )
    w /= np.sqrt(counts[inv])
    # Right/left equivariance. Estimate all directions (including image axis signs) from data.
    d = np.r_[basis, basis * [1, 1, 1, -1]]
    y = np.r_[pose, pose * [1, -1]]
    ww = np.tile(w, 2)[:, None]
    q = ww.copy()
    for _ in range(6):
        lin = np.linalg.lstsq(d * q, y * q, rcond=None)[0]
        q = ww / np.sqrt(1 + ((d @ lin - y) / 0.05) ** 2).mean(axis=1, keepdims=True)
    # DC response and first-order lag fitted to public motion, excluding contacts.
    pxy = p[:, :, :2]
    dx = pxy[:, 1:] - pxy[:, :-1]
    free = np.cumsum(contact, axis=1)[:, 1:] < 0.005
    pred = np.stack([a[:, :-1, :2], -pxy[:, :-1]], axis=-1)[free].reshape(-1, 2)
    g1, g2 = np.linalg.lstsq(pred, dx[free].ravel(), rcond=None)[0]
    return palette, lin.astype(np.float32), np.array([g1 / g2, 1 / g2], dtype=np.float32)


def augment(frame, cue, palette, lin, repeats, rng, device):
    """Chromatic rebinding, image reflection and retinal translation under the same camera."""
    masks = silhouettes(frame, palette)
    assignment = np.where(masks.any(-1), masks.argmax(-1), len(palette))
    count = len(frame)
    pix = torch.as_tensor(frame, device=device)
    pm = torch.as_tensor(assignment, device=device)
    colors = torch.as_tensor(palette, device=device)
    grid = torch.arange(frame.shape[1], device=device)[None, :, None]
    y0 = torch.arange(frame.shape[2], device=device)[None, None, :]
    ix = torch.arange(count, device=device)[:, None, None]
    goal = torch.as_tensor(cue.argmax(-1), device=device)
    mat = torch.as_tensor(lin, device=device)
    dom = torch.eye(len(palette), device=device)
    for k in range(repeats):
        # Permute observed colors without changing which patch is desired.
        perm = torch.as_tensor(rng.random((count, len(palette))).argsort(1), device=device)
        # Binding a second visible pigment to its own cue is a sensory counterfactual.
        available = pm.flatten(1)[:, :, None] == torch.arange(len(palette), device=device)
        other = (available.any(1) & (torch.arange(len(palette), device=device) != goal[:, None])).float()
        intended = torch.where(other.sum(1) > 0, other.argmax(1), goal) if k % 3 == 1 else goal
        c = perm[ix.ravel(), intended]
        flip = torch.as_tensor(rng.integers(0, 2, (count, 1, 1)), device=device)
        shift = torch.as_tensor(rng.integers(-2, 3, (count, 1, 1)), device=device)
        row = torch.where(flip.bool(), 23 - grid, grid)
        idx = (row - shift).clamp(0, 23)
        lab = pm[ix, idx, y0]
        fg = lab < len(palette)
        # Keep the robot, table and background untouched outside the moving patches.
        new_col = colors[perm[ix, lab.clamp(max=len(palette) - 1)]]
        result = pix.clone()
        shifted = pix[ix, idx, y0]
        s = torch.where((pm != len(palette))[..., None], pix[:, :1, 11:12], pix)
        result[..., :3] = torch.where(fg[..., None], new_col, s[..., :3])
        result[..., 3] = torch.where(fg, shifted[..., 3], s[..., 3])
        hit = (lab == intended[:, None, None]).float()
        rays = hit * result[..., 3] / hit.sum((1, 2), keepdims=True).clamp(min=1)
        v = torch.stack(
            (
                torch.ones_like(c),
                rays.sum((1, 2)),
                (rays * (y0 - 11.5)).sum((1, 2)),
                (rays * (grid - 11.5)).sum((1, 2)),
            ),
            1,
        )
        yield result.flatten(1), dom[c], v @ mat


def pack_xy(vis, infant, multi, rng, device, repeats=12):
    palette, lin, plant = ground(infant, multi)
    examples = infant + multi
    early = np.stack([o.obs_seq[[0, 6, 12], 26:] for o in examples]).reshape(-1, 24, 24, 4)
    intents = np.repeat(np.stack([o.obs_seq[0, 22:26] for o in examples]), 3, axis=0)
    idx = np.arange(len(early))
    features, targets = [], []
    vis.to(device)
    with torch.no_grad():
        for sample in np.array_split(idx, 4):
            for x, c, target in augment(
                early[sample], intents[sample], palette, lin, repeats, rng, device
            ):
                v = vis.encode_features(x, c)
                features.append(torch.cat([c, v], 1))
                targets.append(target)
        x = torch.tensor(early.reshape(len(idx), -1), device=device)
        c = torch.tensor(intents, device=device)
        raw = torch.cat((c, vis.encode_features(x, c)), 1)
        mask = (silhouettes(early, palette) * intents[:, None, None]).sum(-1)
        y = torch.as_tensor(moments(early, mask) @ lin, dtype=torch.float32, device=device)
    vis.cpu()
    return torch.cat(features), torch.cat(targets), raw, y, plant, lin


def fit_xy(aim, vis, infant, multi, device, seed, epochs=100, repeats=12):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x, y, val_x, val_y, plant, lin = pack_xy(
        vis, infant, multi, np.random.default_rng(seed), device, repeats
    )
    aim.to(device)
    opt = torch.optim.AdamW(aim.parameters(), lr=0.004, weight_decay=0.0005, fused=(device == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    weight = torch.tensor([1.0, 1.5], device=device)
    for epoch in range(epochs):
        for i in torch.randperm(len(x), generator=gen).to(device).split(1024):
            pred = aim(x[i])
            loss = ((pred - y[i]).abs() * weight).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        err = (aim(val_x) - val_y).reshape(-1, 3, 2).mean(1)
        mae = torch.stack([part.abs().mean(0) for part in err.split([len(infant), len(multi)])])
    aim.cpu()
    return dict(plant=plant.tolist(), lin=lin.tolist(), motor_error_xy=mae.tolist(), n=len(x))

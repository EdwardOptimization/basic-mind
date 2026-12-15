"""Public scalar deficit calibration. No gradients or scalar labels reach sensory prediction."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import nnls
from scipy.stats import rankdata
from .sensory import (D_IMPACT, KNOTS, contact_history, hazard_parts, summary_features,
                      progress_score)
from .collect import sha


def public_returns(root, groups):
    series = []
    for i in groups:
        folder = Path(root) / "shared" / "contact" / f"{i:02d}"
        path = folder / "public_return.npy"
        assert json.loads((folder / "seal.json").read_text())["returns"] == sha(path)
        series.append(np.load(path, allow_pickle=False))
    return np.stack(series).reshape(-1)


def inverse_response(x, u):
    """Identify incremental inertia on the first commanded move, then drag.

    Sorted support of the initial unloaded afferent replaces hidden physical
    constants. At deployment interpolate smoothly rather than querying metadata.
    """
    v = x[:, :, 5:8].numpy().astype(float)
    a = u[:, :, :3].numpy().astype(float)
    s = x[:, 0, 21].numpy()
    knots = np.unique(s)
    assert knots.size == 4
    anchors = []
    for k in knots:
        obs = v[s == k]
        act = a[s == k]
        nu = np.where(np.abs(obs[:, 1]) > 1.e-6, obs[:, 1], np.nan)
        m = np.nanmedian(act[:, 0] / nu, axis=0)
        drag = (act[:, 1] - m * (obs[:, 2] - obs[:, 1])) / np.where(
            np.abs(obs[:, 1]) > .01, obs[:, 1], np.nan)
        d = np.nanquantile(drag, .10, axis=0).clip(.02, .55)
        anchors.append(np.r_[k, m, d])
    result = torch.tensor(np.stack(anchors), dtype=torch.float32)
    assert result.isfinite().all() and torch.all(result[:, 1:] > 0)
    return result


def rank_auc(target, scores):
    scores = np.asarray(scores)
    y = np.asarray(target, dtype=bool)
    assert np.isfinite(scores).all() and scores.shape == y.shape
    k = int(y.sum())
    if k == 0 or k == len(y):
        return None
    return float((rankdata(scores)[y].sum() - k * (k + 1) / 2) / (k * (len(y) - k)))


def deficit(y, cue, total):
    # Expected attainable continuous travel credit, excluding completion bonuses.
    # No Boolean outcomes and no simulated force threshold. A full lost life-unit
    # corresponds to four units of foregone reward in the public return schedule.
    progress = progress_score(y, cue).detach().cpu().numpy()
    return np.clip((progress - total) / 4., 0., 1.)


def fit_law(stats, loss):
    """Nonnegative additive hazard, monotone for every measured dose and each window."""
    dose = stats[:, 2:].double().numpy().reshape(-1, 2, D_IMPACT).clip(0.)
    # Bounded linear splines with train-only empirical knots.
    grid = np.quantile(dose, [0., .4, .63, .80, .91, .975, 1.], axis=0)
    knots = grid[:-1].transpose(1, 2, 0)
    scale = (1. / np.maximum(np.diff(grid, axis=0), .015)).transpose(1, 2, 0)
    A = np.clip((dose[:, :, :, None] - knots) * scale, 0., 1.).reshape(len(loss), -1)
    # A motor can consume power in a perfectly safe hold. Give the long-lived
    # pressure term a co-temporal contact measurement instead of adding the
    # largest isolated command to an unrelated later peak. Standalone work and
    # single-tick products remain forecast targets and diagnostics.
    active = np.ones(A.shape[1], dtype=bool)
    active.reshape(2,D_IMPACT,KNOTS)[:,[8,9,10,14]] = False
    A = A[:,active]
    w = np.sqrt(1. + .5 * loss)
    reg = np.sqrt(1.5)
    # A weak strictly positive floor preserves both receptor gradients.
    floor = np.full(A.shape[1], .0001)
    slope = nnls(np.vstack((w[:, None] * A, reg * np.eye(A.shape[1]))),
                 np.r_[w * (loss - A @ floor), np.zeros_like(floor)])[0] + floor
    full = np.zeros(len(active))
    full[active] = slope
    slope = full
    assert KNOTS == slope.size // (2 * D_IMPACT)
    return torch.tensor(np.stack([knots, scale, slope.reshape(knots.shape)]), dtype=torch.float32)


def contacts(x, u, inverse):
    return summary_features(x[:, 1:], contact_history(x, u, inverse), x[:, 0, 22:26])


def crossfit(x, u, public, folds=5):
    """Entire groups out. Neither inverse, quantiles nor coefficients see test groups."""
    loss = np.empty(len(public))
    risk = np.zeros_like(loss)
    splits = np.arange(len(public)) // 33 % folds
    for f in range(folds):
        a = splits != f
        b = ~a
        inverse = inverse_response(x[a], u[a])
        y = contacts(x, u, inverse)
        yloss = deficit(y, x[:, 0, 22:26], public)
        law = fit_law(y[a], yloss[a])
        loss[b] = yloss[b]
        risk[b] = sum(hazard_parts(y[b], law)).sum(-1).numpy()
    return risk, loss

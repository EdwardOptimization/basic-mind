"""Only local sensor recordings and post-shell channel histories."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import minimum_spanning_tree


def claim(S, R, U):
    n = U.shape[1]
    # inverse command response, sensor row -> channel
    H = np.linalg.lstsq(U, S[1:, :, 12], rcond=None)[0].T
    i, p = linear_sum_assignment(-abs(H))
    sign = np.sign(H[i, p])
    v = S[:, :, 1]
    J = np.linalg.lstsq(np.c_[U[:, p] * sign, v[:-1]], np.diff(v, axis=0), rcond=None)[
        0
    ][:n]
    W = abs(J) / np.maximum(abs(J.diagonal()[:, None]), 1e-6)
    W = W + W.T
    np.fill_diagonal(W, 0)
    C = (minimum_spanning_tree(-W).toarray() < 0).astype("f")
    C = C + C.T
    # child rotation divided by measured hinge rotation matches parent or common base
    from scipy.spatial.transform import Rotation

    candidates = []
    for axis in np.eye(3):
        P = R @ Rotation.from_rotvec(
            (-S[:, :, 0, None] * axis).reshape(-1, 3)
        ).as_matrix().reshape(R.shape)
        candidates.append(P)
    P = np.stack(candidates, 2)
    err = ((P[:, :, :, None] - R[:, None, None]) ** 2).sum((-1, -2)).mean(0)
    # subtract hinge spin to predict parent's world angular velocity
    omega = S[:, :, 14:17]
    residual = omega[:, :, None, :] - R.swapaxes(-1, -2) * v[:, :, None, None]
    spin = residual[:, :, :, None] - omega[:, None, None]
    err += (spin**2).sum(-1).mean(0)
    err /= 1 + W[:, None, :]
    err[i, :, i] = np.inf
    parent = err.min(1).argmin(1)
    root = err.min((1, 2)) > 1e-9
    K = np.zeros_like(C)
    K[i[~root], parent[~root]] = 1
    K = K + K.T
    # sibling test using shared reconstructed parent attitude
    for a in i[root]:
        for b in i[root & (i < a)]:
            d = P[:, a, :, None] - P[:, b, None]
            spin = residual[:, a, :, None] - residual[:, b, None]
            if ((d * d).sum((-1, -2)) + (spin * spin).sum(-1)).mean(0).min() < 1e-9:
                K[a, b] = K[b, a] = 1
    return p, sign, C, K


def vertical(S):
    z = S[:, :, 13]
    # local vertical response per unit change in gravity projection
    g = S[:, :, 2:5]
    dg = np.diff(g, axis=0) * 50
    return np.c_[
        np.sqrt((dg**2).sum(-1).mean(0)),
        (dg * z[1:, :, None]).mean(0),
        np.gradient(g, axis=0).transpose(1, 0, 2).reshape(len(z.T), -1) * 50,
        z.T,
    ]


def modes(A, F):
    d = A.sum(1)
    # degree contrast blends in coupled lift/sweep mode
    h = np.clip(d - 2, 0, 1)
    mix = h.max()
    w, V = np.linalg.eigh(np.diag(d) - A)
    x = V[:, 1]
    x = x / max(abs(x).max(), 1e-6) * max(1, (len(x) - 1) / 2) if d.max() else x * 0
    # gravity derivative along local lateral axis positive for positive roll
    side = np.where(F[:, 2] >= 0, -1, 1)
    for i in np.where(h > 0)[0]:
        for j in np.where((d == 1) & (A[i] > 0))[0]:
            # Relative vertical COM motion regressed on both gravity derivatives.
            # Hinge about lateral axis leaves that projection shared.
            dg = F[:, 4:457].reshape(len(F), 151, 3)
            X = np.c_[dg[i], dg[j, :, ::2]]
            side[i] = np.sign(
                np.linalg.lstsq(X, F[i, 457:] - F[j, 457:], rcond=1e-4)[0][1]
            )
    return x, h, side, mix

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation


def claim(S, R, U):
    H = np.linalg.lstsq(U, S[1:, 1:, 12], rcond=None)[0].T
    i, p = linear_sum_assignment(-abs(H))
    polarity = np.sign(H[i, p])
    rel = R[:, :, None].swapaxes(-1, -2) @ R[:, None, 1:]
    rv = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(rel.shape[:-1])
    omega = (R @ S[..., 8:11, None])[..., 0]
    spin = (
        R[:, :, None].swapaxes(-1, -2)
        @ (omega[:, None, 1:] - omega[:, :, None])[..., None]
    )[..., 0]
    x = S[:, None, 1:, :2]
    axis = (rv * x[..., 0, None] + spin * x[..., 1, None]).sum(0)
    axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-12)
    cost = (
        (rv - axis * x[..., 0, None]) ** 2 + (spin - axis * x[..., 1, None]) ** 2
    ).sum((0, 3))
    cost[i + 1, i] = np.inf
    G = np.zeros((len(i) + 1,) * 2, "f")
    G[cost.argmin(0), i + 1] = 1
    return p, polarity, np.maximum(G, G.T)


def route(u, p, polarity):
    out = np.empty_like(u)
    np.put_along_axis(out, p, u * polarity, axis=-1)
    return out

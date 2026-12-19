import torch as t
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import minimum_spanning_tree


@t.no_grad()
def excite(n, b, amp, block):
    if block > 2:
        time = np.arange(150, dtype="f")[:, None] + 0.5
        wave = np.cos(time * (np.pi / 150) * (block + np.arange(n, dtype="f")[None, :]))
        return (
            t.tensor(wave * amp, device="cuda")[:, None].expand(-1, b, -1).contiguous()
        )
    # independent orthogonal codes with opposite second half of each block
    x = np.random.default_rng(797 + n).standard_normal((b, 150 // block, n)).astype("f")
    q = np.linalg.qr(x)[0]
    u = (
        np.stack([q, -q], 2).reshape(b, 150, n)
        if block == 2
        else q - q.mean(1, keepdims=True)
    )
    if block == 1:
        u = np.linalg.qr(u)[0]
    return t.tensor(u / u.std(1, keepdims=True) * amp, device="cuda").transpose(0, 1)


def orient(w, root):
    n = len(w)
    edges = minimum_spanning_tree(-w.astype("d") - 1e-6).toarray()
    g = edges + edges.T
    a = np.zeros_like(w)
    queue = [root]
    for i in queue:
        for j in np.flatnonzero(g[i]):
            if j not in queue:
                queue.append(j)
                a[j, i] = 1
    assert len(queue) == n
    return a


def dynamics(u, x, current, mix, lever):
    # only joint rate, two linear velocities and current
    m = (
        np.einsum("tbqk,tbp->bqpk", np.diff(x, axis=0), u)
        / np.square(u).sum(0)[:, None, :, None]
    )
    out = []
    for r in m:
        p = linear_sum_assignment(-(abs(r[:, :, 0]) + current * abs(r[:, :, 3])))[1]
        v = r[:, p, 0]
        sign = np.where(v.diagonal() < 0, -1, 1).astype("f")
        v = v * sign
        lin = np.linalg.norm(r[:, p, 1:3], axis=-1)
        norm = lambda a: a / (np.abs(a.diagonal())[None, :] + 0.001)
        cross = norm(-v)
        speed = lin / (abs(v.diagonal())[None, :] + 0.001)
        w = cross + mix * speed
        asym = cross + lever * speed
        root = (asym.sum(0) - asym.sum(1)).argmax()
        out.append((p, sign, orient(w + w.T, root)))
    return tuple(np.stack(a) for a in zip(*out))


def geometry(x):
    angle = np.arctan2(x[..., 2], x[..., 3])
    diff = angle - x[..., 0]
    root = (1 - np.cos(diff)).mean(0).argmin(-1)
    cost = (1 - np.cos(diff[..., None] - angle[:, :, None, :])).mean(0)
    a = np.eye(x.shape[2], dtype="f")[cost.argmin(-1)]
    a[np.arange(len(a)), root] = 0
    return a


@t.no_grad()
def claim(u, trace, hp):
    assert not t.is_grad_enabled() and trace.shape == (151, *u.shape[1:], 8)
    assert all(
        v.dtype == t.float32 and not v.requires_grad and t.isfinite(v).all()
        for v in (u, trace)
    )
    x = trace.cpu().numpy()
    p, s, a = dynamics(u.cpu().numpy(), x[..., [1, 4, 5, 7]], *hp)
    return tuple(t.as_tensor(v, device=u.device) for v in (p, s, a, geometry(x)))


def endpoint(a):
    from scipy.sparse.csgraph import shortest_path

    g = a + a.T
    dist = shortest_path(g, directed=False, unweighted=True)
    root = np.where(dist.max(1) == dist.max())[0][0]
    assert g[root].sum() == 1
    return g * (dist[root, :, None] > dist[root, None, :])


@t.no_grad()
def pure(u, channels):
    assert channels.shape == (151, *u.shape[1:], 4) and not t.is_grad_enabled()
    p, s, a = dynamics(u.cpu().numpy(), channels.cpu().numpy(), 1, 0, -1)
    return tuple(
        t.as_tensor(v, device=u.device)
        for v in (p, s, a, np.stack(list(map(endpoint, a))))
    )

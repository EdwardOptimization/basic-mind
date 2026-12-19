"""Independent scalar check of neighbor scoring, per-node elites and recentering."""

from controllers import local, local_hp, matrices, tree, t, D
import numpy as np


@t.no_grad()
def check_local(cfg):
    rng = np.random.default_rng(4507)
    n = 7
    parents = tree(n)
    A = matrices(parents)[0]
    gamma, s1, s2, E, _ = cfg

    def tensor(*shape):
        return t.tensor(rng.normal(size=shape), device=D, dtype=t.float32)

    s = t.zeros(1, 1, n, 8, device=D)
    prev = tensor(1, 1, n) * 0.1
    noise = tensor(2, 64, 1, n)
    goal = tensor(6, 1, 1, n) * 0.2
    log = []
    ledger = []

    def predict(state, action, A):
        z = state.clone()
        z[..., 0] = 0.4 * state[..., 0] + 0.2 * action
        risk = action.sigmoid()
        log.append((z[..., 0].cpu().numpy()[0, :, 0], risk.cpu().numpy()[0, :, 0]))
        return z, risk

    actual, _ = local(
        s, A, predict, goal, prev, noise, 0.3, 0.006, local_hp(s, [cfg], A), ledger
    )
    assert ledger == [(32, 6)] * 2
    mu = np.tile(prev.cpu().numpy().reshape(n), (6, 1))
    for round_id, sig in enumerate([s1, s2]):
        cost = np.zeros((32, n))
        actions = []
        a, b = noise.cpu().numpy()[:, round_id * 32 : (round_id + 1) * 32, 0]
        for j in range(6):
            u = np.clip(mu[j] + sig * (a * (1 - j / 5) + b * (j / 5)), -1, 1)
            u[0], u[1] = mu[j], 0
            actions.append(u)
            theta, r = log[round_id * 6 + j]
            cost += (theta - goal[j, 0, 0].cpu().numpy()) ** 2 + 0.3 * r + 0.006 * u**2
        for i in range(n):
            hood = [k for k, p in enumerate(parents) if p == i or parents[i] == k]
            order = sorted(
                range(32),
                key=lambda k: (
                    cost[k, i] + gamma * sum(cost[k, j] for j in hood) / len(hood)
                ),
            )
            mu[:, i] = np.array(actions)[:, order[:E], i].mean(1)
    np.testing.assert_allclose(mu[0], actual.cpu().numpy()[0, 0], atol=1e-6)

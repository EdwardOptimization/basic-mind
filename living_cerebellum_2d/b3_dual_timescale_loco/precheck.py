from guard import *
import numpy as np


@t.no_grad()
def trial(seed, n):
    params = t.cartesian_prod(
        *[
            t.tensor(v, device=D)
            for v in [
                [0.35, 0.7, 1.0],
                [4.0, 8.0, 12.0, 16.0],
                [-2.0, -1.0, 1.0, 2.0],
                [-0.3, 0.0, 0.3],
            ]
        ]
    )
    params = t.cat([params, params[:1] * 0])
    a, w, h, c = params.T[:, :, None, None]
    B = 24
    env = SoupEnv(seed, n, B, 500, copies=len(params))
    depth = t.arange(n, device=D)
    x = [env.x]
    force = []
    for i in range(500):
        goal = a * (w * 0.02 * (i + 1) - h * depth).sin() + c
        s = env.s.view(-1, B, n, 8)
        u = (2 * (goal - s[..., 0]) - 0.35 * s[..., 1]).clamp(-1, 1)
        env.step(u.flatten(0, 1))
        x.append(env.x)
        force.append(env.s[..., 6])
    X = t.stack(x).view(501, -1, B)
    v = (X[-1] - X[100]) / 8
    assert t.isfinite(v).all()
    print(seed, n, v.mean(1).max().item(), flush=True)
    return (
        params.cpu().numpy(),
        v.cpu().numpy(),
        ((X[-1] - X[0]) / 10).cpu().numpy(),
        t.stack(force).std(0).view(-1, B, n).mean((1, 2)).cpu().numpy(),
    )


if __name__ == "__main__":
    data = [trial(i, n) for n in (3, 4, 2) for i in (1, 2)]
    P = data[0][0]
    V, X, F = [np.stack(x) for x in list(zip(*data))[1:]]
    np.savez("physical.npz", P=P, V=V, X=X, F=F)
    for j in V[:4].mean((0, 2)).argsort()[-6:]:
        print(j, P[j], V[:, j].mean(1), X[:, j].mean(1))
    print("N2", V[-2:].mean((0, 2)).max())

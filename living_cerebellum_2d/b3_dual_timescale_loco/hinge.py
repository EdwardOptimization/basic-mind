from precheck import *


@t.no_grad()
def hinge(seed):
    env = SoupEnv(seed, 2, 24, 500, copies=12)
    x = [env.x]
    P = t.cartesian_prod(
        t.tensor([0.35, 0.7, 1.0], device=D), t.tensor([4.0, 8.0, 12.0, 16.0], device=D)
    )
    for i in range(500):
        s = env.s.view(12, 24, 2, 8)
        u = t.zeros_like(s[..., 0])
        u[..., 1] = (
            2 * ((P[:, 0] * (P[:, 1] * 0.02 * (i + 1)).sin())[:, None] - s[..., 1, 0])
            - 0.35 * s[..., 1, 1]
        ).clamp(-1, 1)
        env.step(u.flatten(0, 1))
        x.append(env.x)
    return t.stack(x).view(501, 12, 24).cpu().numpy()


np.save("hinge.npy", np.stack([hinge(i) for i in [1, 2]]))

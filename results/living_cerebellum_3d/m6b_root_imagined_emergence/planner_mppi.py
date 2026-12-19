from model_root_3d import *

H, C, K = 20, 48, 4


@t.no_grad()
def plan(model, s, R, A, direction, prev, mean, noise, linear, random_only, horizon):
    b, c, k, n = noise[:, 0].shape
    for j, sigma in enumerate((0.32, 0.16)):
        delta = (
            F.interpolate(
                noise[:, j].transpose(-1, -2).reshape(b * c, n, k),
                size=H,
                mode="linear",
                align_corners=True,
            )
            .reshape(b, c, n, H)
            .transpose(-1, -2)
        )
        paths = (mean[:, None] + sigma * delta).clamp(-0.52, 0.52)
        if random_only:
            return paths[:, 0]
        state = s[:, None].expand(b, c, n + 1, 13)
        rot = R[:, None].expand(b, c, n + 1, 3, 3)
        last = prev[:, None]
        cost = 0.0
        for i in range(horizon):
            a = pad(shell(state[..., 1:, :], paths[:, :, i]))
            if linear:
                p, r = model.pred(state, a, A)
                r = r.clamp(0, 1)
            else:
                p, r = model.pred(state, a, A, rot)
            rot, state = roll(rot, state, p)
            progress = (
                direction[:, None] * mv(rot[:, :, 0], state[:, :, 0, 5:8] * 2)
            ).sum(-1)
            tilt = 1 - rot[:, :, 0, 2, 2]
            penalty = (
                0.3 * r
                + 0.65 * state[..., 0].square()
                + 0.18 * a.square()
                + 0.28 * (a - last).square()
            )
            cost = cost + 0.94**i * (
                -progress
                + 1.4 * tilt
                + 6 * F.relu(tilt - 0.25).square()
                + penalty[..., 1:].mean(-1)
            )
            last = a
        weights = (-cost / (0.008 * horizon)).softmax(1)
        mean = (paths * weights[:, :, None, None]).sum(1)
    return mean

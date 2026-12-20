from model_root_3d import Causal, T, t, F, shell, pad, roll

H, C = 5, 24


def pd(s, ref):
    return (1.85 * (ref - s[..., 0]) - 0.64 * s[..., 1] + 0.36 * ref).clamp(-0.49, 0.49)


@t.no_grad()
def plan(model, s, R, A, ref, noise, prev):
    state = s[:, None].expand(-1, C, -1, -1)
    rot = R[:, None].expand(-1, C, -1, -1, -1)
    last = prev[:, None]
    sign = t.where(model.alpha[:, None, 1:] < 0, -1.0, 1.0)
    cost = 0.0
    for i in range(H):
        target = ref[:, None, i]
        joints = state[..., 1:, :]
        delta = noise[:, :, 0] * (1 - i / (H - 1)) + noise[:, :, 1] * (i / (H - 1))
        u = shell(joints, (pd(joints, target) + 0.12 * delta).clamp(-0.52, 0.52)) * sign
        a = pad(u)
        if i == 0:
            first = a
        p, r = model.pred(state, a, A, rot)
        rot, state = roll(rot, state, p)
        tilt = 1 - rot[:, :, 0, 2, 2]
        penalty = (
            3 * (state[..., 1:, 0] - target).square()
            + 0.35 * r[..., 1:]
            + 0.08 * (a - last)[..., 1:].square()
        )
        cost = cost + 0.94**i * (
            1.4 * tilt + 6 * F.relu(tilt - 0.25).square() + penalty.mean(-1)
        )
        last = a
    return (first * (-cost / (0.008 * H)).softmax(1)[..., None]).sum(1)

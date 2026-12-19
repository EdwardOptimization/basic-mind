from models import *

H, K = 6, 64
arms = [
    "NoZ-MPC",
    "Logit",
    "Mod",
    "Frozen-Mod",
    "Prior-RLS",
    "Online-RLS",
    "NoZ-1StepGrad",
    "Pure-Reflex",
    "NoReflex-PD",
]
tasks = ["PostureTrack", "LocoVel"]


def shell(s, u):
    r = reflex(s)
    return (1 - r) * u - r * (0.45 * s[..., 0] + 0.5 * s[..., 1]).tanh()


def loss(p, r, u, target, hp):
    a = t.stack(
        [(p[:, 0, ..., 0] - target).square(), (p[:, 1, ..., 4] - 0.35).square()], 1
    )
    return a + hp[:, 0] * (r) + hp[:, 1] * u.square()


@t.no_grad()
def plan(s, A, bank, goal, hp, prev):
    # one CEM iteration, smooth knots, shared noise across all model arms
    n = s.size(-2)
    knots = t.randn(2, 1, 2, K, s.size(-3), n, device=D) * 0.6
    v = s[:, :, None].expand(-1, -1, K, -1, -1, -1)
    score = 0
    for j in range(H):
        u = (prev[:, :, None] + knots[0] * (1 - j / 5) + knots[1] * (j / 5)).clamp(
            -1, 1
        )
        u[:, :, 0] = prev
        u[:, :, 1] = 0
        if j == 0:
            first = u
        v, r = bank.predict(v, shell(v, u), A)
        score = score + loss(v, r, u, goal[j], hp).mean(-1)
    elite = score.topk(6, dim=2, largest=False).indices
    return first.gather(2, elite[..., None].expand(-1, -1, -1, -1, n)).mean(
        2
    ), score.abs().amax()


def gradient(net, s, A, goal, hp, prev, lr):
    with t.enable_grad():
        u = prev.detach().requires_grad_()
        p, r = net(s, shell(s, u), t.zeros_like(s), A)
        J = loss(p, r.sigmoid(), u, goal, hp).sum()
        (g,) = t.autograd.grad(J, u)
    return (prev - lr * g).clamp(-1, 1)

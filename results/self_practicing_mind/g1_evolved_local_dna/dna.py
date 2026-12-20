import torch as t

N = 163


def step(p, w, g, h, mod, lr):
    # batch, scalar, feature
    a, b, c, d = p.split([96, 16, 48, 3], -1)
    x = t.stack(
        [
            g.sign() * t.log1p(g.abs() * 1e4),
            g.tanh(),
            w.tanh(),
            *h.unbind(-1),
            mod.expand_as(g),
        ],
        -1,
    )
    y = (
        (x @ a.reshape(-1, 6, 16) + b[:, None]).tanh() @ c.reshape(-1, 16, 3)
        + d[:, None]
    ).tanh()
    return w + lr * y[..., 0], h.lerp(y[..., 1:], 0.25)

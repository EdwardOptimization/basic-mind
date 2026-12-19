"""Independent checks on local differentiation and update isolation, after lock."""

from run_b2b import *


@t.no_grad()
def check():
    cfg = validate()
    e = SoupEnv(1, 3, 8, 160)
    s = e.s[None]
    a = e.U[:, 0][None]
    A = e.A
    e.it.close()
    net = load(1)
    bank = Causal(net, s, [cfg["params"]])
    du = cfg["params"][3]

    def forward(x):
        return net(s, x, t.zeros_like(s), A)[0]

    def diagonal(x):
        columns = []
        for i in range(3):
            h = t.zeros_like(x)
            h[..., i] = du
            columns.append(((forward(x + h) - forward(x - h)) / (2 * du))[..., i, :])
        return t.stack(columns, -2)

    j = diagonal(a)
    p = forward(a)
    z = p + 0.2 * j
    e = z - p
    err = e.norm(dim=-1)
    m = (4 * (err / (err + 0.05) - 2.5)).sigmoid()
    base, high = cfg["params"][:2]
    g = (
        (base + (high - base) * m)
        * (j * e).sum(-1)
        / ((0.001 + (j * j).sum(-1)) * (1.01 + a * a))
    )
    bank.update(s, a, A, z, 0, False)
    assert t.allclose(bank.beta, g, atol=1.0e-6)
    assert t.allclose(bank.alpha, 1 + g * a, atol=1.0e-6)
    assert not any(calls.values())
    return float((bank.beta - g).abs().max())


if __name__ == "__main__":
    print(check())

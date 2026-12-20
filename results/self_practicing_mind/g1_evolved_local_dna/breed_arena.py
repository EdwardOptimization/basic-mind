import torch as t, time, csv, json
from dna import step, N

D = "cuda"
P, B, H = 50, 5, 8
L = P * B
shapes = [(3, 19, H), (3, H, 12), (25, H), (H, 6), (25, H), (H, 1)]
sizes = [t.Size(s).numel() for s in shapes]


def unpack(w):
    return [a.view(L, *s) for a, s in zip(w.split(sizes, 1), shapes)]


def rand(*s):
    return t.randn(*s, device=D)


def worlds():
    # identical train worlds for mirrored candidates, separate held-out batch
    mask = (t.arange(6, device=D) < t.arange(2, 7, device=D)[:, None]).float()
    port = (t.rand(B, 6, device=D) + 2 * (1 - mask)).argsort(1)
    wiring = t.eye(6, device=D)[port] * rand(B, 6, 1).sign() * mask[:, :, None]
    w = t.cat(
        [
            (rand(B, *s) * scale / s[-2] ** 0.5).flatten(1)
            for s, scale in zip(shapes, [1, 0.025, 1, 0.07, 1, 0.05])
        ],
        1,
    )
    return [
        mask,
        wiring,
        rand(B, 6, 6) * 0.12,
        w,
        rand(16, B, 6).repeat_interleave(8, 0).tanh() * 0.6,
        rand(128, B, 6, 6),
        rand(128, B, 6, 6),
        rand(128, B, 6, 12),
        (rand(128, B, 3, 6) < 0.674).float(),
    ]


def batch(a, v):
    return t.cat([a.repeat(P - 1, *([1] * (a.ndim - 1))), v])


def block(
    psi,
    mask,
    wire,
    coup,
    w,
    h,
    q,
    v,
    x,
    u,
    err,
    goal,
    expl,
    force,
    sensor,
    boot,
    noise,
    gain,
    bias,
):
    w = w.detach().requires_grad_()
    A, M, C, E, F, G = unpack(w)

    def mm(x, a):
        return (x[:, None] @ a).squeeze(1)

    def net(x, u, c, e):
        return (
            t.cat(
                [
                    x,
                    u,
                    goal[:, None].expand(-1, x.size(1), -1),
                    t.ones_like(x[:, :, :1]),
                ],
                2,
            )
            @ c
        ).tanh() @ e

    def pol(x, u):
        return net(x, u, C, E).tanh() * mask[:, None]

    def pred(x, u, a, b):
        return (t.cat([x, u, t.ones_like(x[:, :, :1])], 2)[:, None] @ a).tanh() @ b

    def cost(x):
        return ((x[..., :6] - goal[:, None]) * mask[:, None]).norm(dim=-1)

    rows = []
    with t.no_grad():
        for j in range(6):
            a = (pol(x[:, None], u[:, None])[:, 0] + 0.19 * expl[:, j]).clamp(
                -1, 1
            ) * mask
            v = (
                0.86 * v
                + 0.22
                * (
                    gain * mm(u, wire)
                    + bias
                    - 0.55 * q.sin()
                    + mm(q.sin(), coup)
                    + noise * 0.03 * force[:, j]
                )
            ) * mask
            q = q + 0.27 * v
            y = t.cat([q, v], 1) + noise * 0.0025 * sensor[:, j] * mask.repeat(1, 2)
            rows.append((x, u, a, y, ((q - goal) * mask).norm(dim=1)))
            x, u = y, a
    X, U, R, Y, costs = [t.stack(r, 1) for r in zip(*rows)]
    residual = pred(X, U, A, M) - (Y - X)[:, None]
    pe = residual.square().mean(-1)
    with t.no_grad():
        err = 0.67 * err + 0.33 * residual.mean(1).square().mean((1, 2))[:, None]
        target = cost(Y) + 0.94 * net(Y, R, F, G).squeeze(-1)
    loss = (pe * boot).mean((1, 2)) + 0.05 * (
        target - net(X, U, F, G).squeeze(-1)
    ).square().mean(1)
    for j in range(6):
        a = pol(X, U)
        heads = pred(X, U, A.detach(), M.detach())
        X, U = X + heads.mean(1), a
        loss = loss + 0.94**j * (
            cost(X)
            + 0.095 * a.square().mean(2)
            + 180 * heads.var(1, unbiased=False).mean(2)
        ).mean(1)
    loss = loss + 0.94**6 * net(X, U, F.detach(), G.detach()).mean((1, 2))
    grad = t.autograd.grad(loss.sum(), w)[0]
    with t.no_grad():
        w, h = step(psi, w, grad, h, (err * 1000).tanh(), 0.002)
        return w, h, q, v, x, u, err, -costs.mean(1) - pe.mean((1, 2))


def main():
    t.cuda.set_per_process_memory_fraction(
        2.45 * 2**30 / t.cuda.get_device_properties(0).total_memory
    )
    t.manual_seed(781)
    start = time.monotonic()
    center = rand(N) * 0.18
    t.save(center.cpu(), "raw/random_dna.pt")
    val = worlds()
    buffers = None
    best = -float("inf")
    with open("results/breeding_curve.csv", "w") as f:
        log = csv.writer(f)
        log.writerow(
            ["generation", "mean", "best", "val", "random_val", "seconds", "reserved"]
        )
        for gen in range(251):
            eps = rand(24, N)
            sigma = 0.065 - 0.04 * gen / 250
            pop = t.cat(
                [center + sigma * eps, center - sigma * eps, center[None], center[None]]
            ).repeat_interleave(B, 0)
            train = worlds()
            mask, wire, coup, w = [batch(a, b) for a, b in zip(train[:4], val[:4])]
            q = t.zeros_like(mask)
            state = [
                w,
                t.zeros(L, w.size(1), 2, device=D),
                q,
                q,
                q.repeat(1, 2),
                q,
                q[:, :1],
            ]
            score = 0
            for k in range(128):
                data = [batch(a[k], b[k]) for a, b in zip(train[4:], val[4:])]
                args = [
                    pop,
                    mask,
                    wire,
                    coup,
                    *state,
                    *data,
                    *[
                        t.full((1,), float(a), device=D)
                        for a in (
                            10 if 32 <= k < 64 else 1,
                            -0.5 if 64 <= k < 96 else 1,
                            0.16 if 64 <= k < 96 else 0,
                        )
                    ],
                ]
                if buffers is None:
                    buffers = [a.clone() for a in args]
                    for _ in range(3):
                        block(*buffers)
                    graph = t.cuda.CUDAGraph()
                    with t.cuda.graph(graph):
                        out = block(*buffers)
                for dst, src in zip(buffers, args):
                    dst.copy_(src)
                graph.replay()
                state = out[:-1]
                score = score + out[-1].view(P, B).mean(1) / 128
            now = score[-1].item()
            if gen == 0:
                base = now
            if now > best:
                best = now
                t.save(center.cpu(), "raw/evolved_dna.pt")
            fit = score[:48]
            log.writerow(
                [
                    gen,
                    fit.mean().item(),
                    fit.max().item(),
                    now,
                    base,
                    time.monotonic() - start,
                    t.cuda.max_memory_reserved(),
                ]
            )
            f.flush()
            ranks = fit.argsort().argsort().float() / 47
            center += 0.032 * ((ranks[:24] - ranks[24:]) @ eps) / 24**0.5


if __name__ == "__main__":
    with t.cuda.stream(t.cuda.Stream()):
        main()

import torch as t

t.backends.cuda.matmul.allow_tf32 = False
t.backends.cudnn.allow_tf32 = False
D = "cuda"
t.cuda.set_per_process_memory_fraction(0.105)
t.use_deterministic_algorithms(True)
faults = ["JointLock", "SpringSnap", "PolarityFlip", "FrictionJump"]


def tree(n):
    return {9: [-1,0,0,1,1,2,2,3,5], 5: [-1, 0, 1, 1, 3], 7: [-1, 0, 1, 1, 1, 1, 5]}.get(
        n, list(range(-1, n - 1))
    )


def matrices(p):
    n = len(p)
    A = t.zeros(n, n)
    path = t.eye(n)
    for i, j in enumerate(p):
        if i:
            assert 0 <= j < i
            A[i, j] = 1
            path[i] += path[j]
    return [x.to(D) for x in (A, path)]


def reflex(s):
    x = t.stack([s[..., 7].abs() / 0.72, s[..., 0].abs() / 1.5, s[..., 6] / 1.1], -1)
    return ((x.amax(-1) - 1) * 16).sigmoid()


def mv(M, v):
    return (M @ v.unsqueeze(-1)).squeeze(-1)


@t.no_grad()
def sim(seed, n, B, T=200, fault="", p=None, quiet=False):
    t.manual_seed(seed)
    p = tree(n) if p is None else p
    A, path = matrices(p)

    def rand(lo, hi, k=n):
        return t.rand(B, k, device=D) * (hi - lo) + lo

    m = rand(0.32, 0.6)
    l = rand(0.21, 0.31)
    k = rand(0.6, 1.6)
    b = rand(0.09, 0.18)
    gain = rand(1.2, 2.4)
    g = rand(8, 11, 1)
    mu = rand(0.18, 0.42, 1)
    U = rand(-1, 1, n * ((T + 4) // 5)).reshape(B, -1, n).repeat_interleave(5, 1)
    idx = t.arange(B, device=D)
    hit = (rand(0, n, 1).long() == t.arange(n, device=D)).float()
    pert = t.where(idx[:, None] < B // 2, rand(0.2, 0.55), 1.0)
    eye = t.eye(n, device=D)
    R = t.cat((t.zeros(n, 2, device=D), eye - A), 1)
    arm = (path - 0.5 * eye) * l[:, None]
    end = path * l[:, None]
    # floating root x,y followed by absolute rod angles
    axes = t.eye(n + 2, device=D)
    X = axes[0].expand(B, n, 2 + n)[..., :2]
    Y = axes[1].expand_as(axes).view(1, n + 2, n + 2)[:, :n, :2].expand_as(X)
    q = t.cat((rand(0, 0, 2), rand(-0.45, 0.45)), 1)
    q[:, 1] = 0.06 - mv(end, q[:, 2:].sin()).amin(1).clamp_max(0)
    v = t.zeros_like(q)
    h = 0.004
    base = (
        t.diag_embed(t.cat((q[:, :2] * 0, m * l * l / 12), 1))
        + R.T @ (b[:, :, None] * R) * h
    )
    mask = t.zeros_like(hit)
    pol = t.ones_like(hit)

    def kin():
        c = q[:, 2:].cos()
        s = q[:, 2:].sin()
        J = t.cat((X, -arm * s[:, None]), 2)
        K = t.cat((Y, arm * c[:, None]), 2)
        height = q[:, 1:2] + mv(end, s)
        return c, s, J, K, height

    def obs():
        return t.stack(
            (q @ R.T, v @ R.T / 10, s, c, mv(J, v) / 2, mv(K, v) / 2, F / 30, I / 3), -1
        )

    c, s, J, K, height = kin()
    F = I = t.zeros_like(k)
    states = [obs()]
    actions = []
    energies = []
    mins = []
    corrections = []
    for step in range(T):
        if step == T // 2:
            if fault == "JointLock":
                mask = hit
            if fault == "SpringSnap":
                k = k * (1 - hit)
            if fault == "PolarityFlip":
                pol = 1 - 2 * hit
            if fault == "FrictionJump":
                mu = mu * 5
            if fault == "train":
                gain = gain * pert
                k = k * pert
        r = reflex(states[-1])
        u = (1 - r) * U[:, step] - r * (
            0.45 * states[-1][..., 0] + 0.5 * states[-1][..., 1]
        ).tanh()
        if quiet:
            u = u * 0
        actions.append(u)
        F = t.zeros_like(k)
        for _ in range(5):
            # Lagrange equations M dv = J^T m (gravity - Jdot v) + joint torques
            M = base + J.mT @ (m[:, :, None] * J) + K.mT @ (m[:, :, None] * K)
            inv, info = t.linalg.inv_ex(M)
            w2 = v[:, 2:].square()
            I = 3 * pol * u - 0.18 * (v @ R.T) * (1 - mask)
            torque = gain * I / 3 - k * (q @ R.T)
            rhs = (
                mv(J.mT, m * mv(arm, c * w2))
                + mv(K.mT, m * (mv(arm, s * w2) - g))
                + torque @ R
            )
            v = v + h * mv(inv, rhs)
            if fault == "JointLock" and step >= T // 2:
                row = mask @ R
                d = mv(inv, row)
                proj = d / (row * d).sum(1, True)
                v = v - proj * (row * v).sum(1, True)
                inv = inv - proj[:, :, None] * d[:, None, :]
            # point contacts at proximal root and all distal tips; sequential impulses
            H = t.cat((q[:, 1:2], height), 1)
            Jy = t.cat((Y, end * c[:, None]), 2)
            Jx = t.cat((X, -end * s[:, None]), 2)
            Jy = t.cat((axes[1].expand(B, 1, -1), Jy), 1)
            Jx = t.cat((axes[0].expand(B, 1, -1), Jx), 1)
            for _ in range(4):
                vn = mv(Jy, v)
                pen, j = (H + h * vn).min(1)
                normal = Jy[idx, j]
                tan = Jx[idx, j]
                direction = mv(inv, normal)
                imp = t.where(
                    pen < 0,
                    (-1.12 * vn[idx, j]).relu()
                    / (normal * direction).sum(1).clamp_min(1e-5),
                    0,
                )[:, None]
                v = v + direction * imp
                direction = mv(inv, tan)
                fr = (
                    -(tan * v).sum(1, True)
                    / (tan * direction).sum(1, True).clamp_min(1e-5)
                ).clamp(-mu * imp, mu * imp)
                v = v + fr * direction
                F = (
                    F
                    + imp
                    * ((j - 1).clamp_min(0)[:, None] == t.arange(n, device=D))
                    / 0.02
                )
            q = q + h * v
            c, s, J, K, height = kin()
            lift = (-t.minimum(height.amin(1), q[:, 1])).relu()
            corrections.append(lift.max())
            q[:, 1] += lift
            height += lift[:, None]
            mins.append(t.minimum(height.amin(), q[:, 1].amin()))
        states.append(obs())
        energies.append(
            (
                m
                * (
                    g * (q[:, 1:2] + mv(arm, s))
                    + 0.5 * (mv(J, v) ** 2 + mv(K, v) ** 2)
                    + l * l * v[:, 2:] ** 2 / 24
                )
                + 0.5 * k * (q @ R.T) ** 2
            ).sum(1)
        )
    S = t.stack(states)
    E = t.stack(energies)
    assert t.isfinite(S).all() and t.isfinite(E).all()
    return (
        S,
        t.stack(actions),
        A,
        hit,
        E,
        float(t.stack(mins).min()),
        float(t.stack(corrections).max()),
    )

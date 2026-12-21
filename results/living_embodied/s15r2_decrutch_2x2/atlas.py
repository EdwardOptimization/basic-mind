"""One-second centered 3-D behavior atlas; fixed storage, no CPU policy decisions."""

import runtime  # noqa: F401  (isolate caches before importing Warp or NumPy)
import warp as wp
from warp_brain import A, I

wp.set_module_options({"enable_backward": False})
C = wp.array2d(dtype=wp.vec3)
V = wp.array(dtype=wp.vec3)


@wp.func
def volume(c: C, i: int, m: int):
    mean = wp.vec3()
    for k in range(m):
        mean += c[i, k]
    mean /= float(m)
    cov = wp.mat33()
    for k in range(m):
        x = c[i, k] - mean
        cov += wp.outer(x, x)
    s = 1.0 / (float(m) * 0.1225)
    a = wp.sqrt(1.0 + s * cov[0, 0])
    b = s * cov[1, 0] / a
    d = s * cov[2, 0] / a
    e = wp.sqrt(1.0 + s * cov[1, 1] - b * b)
    f = (s * cov[2, 1] - b * d) / e
    g = wp.sqrt(1.0 + s * cov[2, 2] - d * d - f * f)
    return wp.log2(a) + wp.log2(e) + wp.log2(g)


@wp.func
def distance2(c: C, i: int, m: int, z: wp.vec3):
    best = float(1.0e30)
    for j in range(m):
        best = wp.min(best, wp.length_sq(z - c[i, j]))
    return best


# slots = size, active, frontier, elapsed, fallen, upright seconds
# values = rho, V, cumulative late K, threshold
from warp_brain import T


@wp.kernel
def command(
    st: I,
    job: I,
    n: int,
    x: A,
    b: A,
    cmd: A,
    go: T,
    c: C,
    q: A,
    slots: I,
    values: A,
    acc: V,
):
    i = wp.tid()
    t = st[i, 0]
    if t == 0:
        slots[i, 0] = 1
        values[i, 3] = b[77, i]
    y = 3 * n
    inst = wp.vec3(x[y + 7, i] / 0.2, x[y + 8, i] / 0.2, x[y + 6, i] / 0.8)
    acc[i] += inst
    z = wp.vec3()
    d = float(1.0)
    v = float(0.0)
    if job[i, 2] % 2 == 1:
        for j in range(3):
            z[j] = go[job[i, 1], t // 300, j]
        v = -wp.length(inst - z)
    elif slots[i, 2] == 1:
        v = wp.min(3.0, wp.sqrt(distance2(c, i, slots[i, 0], inst)))
        star = values[i, 3]
        d = wp.clamp(
            0.35 + 1.15 * (values[i, 0] - star) / (1.0 - star + 0.05), 0.35, 1.5
        )
    else:
        k = slots[i, 1]
        z = c[i, k]
        v = -wp.length(inst - z)
        d = wp.clamp(1.0 - q[i, k], 0.0, 1.2)
    for j in range(3):
        cmd[j, i] = z[j]
    cmd[3, i] = v
    cmd[4, i] = d


@wp.kernel
def update(st: I, job: I, cmd: A, c: C, q: A, slots: I, values: A, acc: V):
    i = wp.tid()
    st[i, 0] += 1
    if st[i, 0] % 50 != 0:
        return
    ok = slots[i, 4] == 0
    slots[i, 5] += int(ok)
    slots[i, 4] = 0
    z = acc[i] / 50.0
    r = wp.length(z)
    if r > 3.0:
        z *= 3.0 / r
    acc[i] = wp.vec3()
    m = slots[i, 0]
    idx = slots[i, 1]
    free = job[i, 2] % 2 == 1
    front = slots[i, 2] == 1
    target = wp.vec3(cmd[0, i], cmd[1, i], cmd[2, i])
    success = wp.exp(-wp.length_sq(z - target) / 0.245) if ok else 0.0
    if free:
        values[i, 0] = 0.9 * values[i, 0] + 0.1 * success
    elif not front:
        q[i, idx] = 0.6 * q[i, idx] + 0.4 * success
    added = ok and m < 24 and distance2(c, i, m, z) > 0.1225
    if added:
        c[i, m] = z
        m += 1
        slots[i, 0] = m
        values[i, 1] = volume(c, i, m)
    if not free:
        rho = float(0.0)
        for j in range(m):
            rho += q[i, j]
        rho /= float(m)
        values[i, 0] = rho
        slots[i, 3] += 1
        if added and front:
            slots[i, 1] = m - 1
            slots[i, 2] = 0
            slots[i, 3] = 0
        elif slots[i, 3] >= 6:
            slots[i, 3] = 0
            slots[i, 2] = int(rho > values[i, 3])
            if slots[i, 2] == 0:
                worst = (idx + 1) % m
                for j in range(1, m):
                    k = (idx + 1 + j) % m
                    if q[i, k] < q[i, worst]:
                        worst = k
                slots[i, 1] = worst
    if st[i, 0] > job[i, 3] * 25:
        values[i, 2] += values[i, 0] * values[i, 1]


class Atlas:
    def __init__(self, W):
        self.W = W
        self.c = wp.zeros((W, 24), dtype=wp.vec3)
        self.q = wp.zeros((W, 24))
        self.slots = wp.zeros((W, 6), dtype=int)
        self.values = wp.zeros((W, 4))
        self.acc = wp.zeros(W, dtype=wp.vec3)
        self.args = [self.c, self.q, self.slots, self.values, self.acc]

    def reset(self):
        for a in self.args:
            a.zero_()

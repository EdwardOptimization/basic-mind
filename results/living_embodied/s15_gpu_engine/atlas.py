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


# slots: size, selected index, frontier, seconds since last choice, fallen this second
# values: rho, V3, K, rho_star
@wp.kernel
def command(st: I, n: int, x: A, b: A, cmd: A, c: C, q: A, slots: I, values: A, acc: V):
    i = wp.tid()
    if st[i, 0] == 0:
        slots[i, 0] = 1
        values[i, 3] = b[77, i]
    y = 3 * n
    inst = wp.vec3(x[y + 7, i] / 0.20, x[y + 8, i] / 0.20, x[y + 6, i] / 0.80)
    acc[i] += inst
    m = slots[i, 0]
    k = slots[i, 1]
    z = c[i, k]
    v = -wp.length(inst - z)
    d = wp.clamp(1.0 - q[i, k], 0.0, 1.2)
    if slots[i, 2] == 1:
        z = wp.vec3()
        v = wp.min(3.0, wp.sqrt(distance2(c, i, m, inst)))
        star = values[i, 3]
        d = wp.clamp(
            0.35 + 1.15 * (values[i, 0] - star) / (1.0 - star + 0.05), 0.35, 1.5
        )
    for j in range(3):
        cmd[j, i] = z[j]
    cmd[3, i] = v
    cmd[4, i] = d


@wp.kernel
def update(st: I, up: A, c: C, q: A, slots: I, values: A, acc: V):
    i = wp.tid()
    if up[i, 7] <= 0.0:
        slots[i, 4] = 1
    if st[i, 0] % 50 != 0:
        return
    ok = slots[i, 4] == 0
    z = acc[i] / 50.0
    norm = wp.length(z)
    if norm > 3.0:
        z *= 3.0 / norm
    acc[i] = wp.vec3()
    slots[i, 4] = 0
    m = slots[i, 0]
    idx = slots[i, 1]
    # As in R0, update only an attempted command. Frontier has no practice target.
    if slots[i, 2] == 0:
        success = wp.exp(-wp.length_sq(z - c[i, idx]) / 0.245) if ok else 0.0
        q[i, idx] = 0.6 * q[i, idx] + 0.4 * success
    added = ok and m < 24 and distance2(c, i, m, z) > 0.1225
    if added:
        c[i, m] = z
        m += 1
        slots[i, 0] = m
        values[i, 1] = volume(c, i, m)
    rho = float(0.0)
    worst = int(0)
    for j in range(m):
        rho += q[i, j]
        if q[i, j] < q[i, worst]:
            worst = j
    rho /= float(m)
    values[i, 0] = rho
    values[i, 2] = rho * values[i, 1]
    slots[i, 3] += 1
    if added or slots[i, 3] >= 6:
        slots[i, 1] = worst
        slots[i, 2] = int(rho > values[i, 3])
        slots[i, 3] = 0


class Atlas:
    def __init__(self, W):
        self.W = W
        self.c = wp.zeros((W, 24), dtype=wp.vec3)
        self.q = wp.zeros((W, 24))
        self.slots = wp.zeros((W, 5), dtype=int)
        self.values = wp.zeros((W, 4))
        self.acc = wp.zeros(W, dtype=wp.vec3)
        self.args = [self.c, self.q, self.slots, self.values, self.acc]

    def reset(self):
        for a in self.args:
            a.zero_()

    def tick(self, state, b):
        wp.launch(command, self.W, [state, b.n, b.x, b.b, b.cmd, *self.args])

    def finish(self, state, run):
        wp.launch(update, self.W, [state, run, *self.args])

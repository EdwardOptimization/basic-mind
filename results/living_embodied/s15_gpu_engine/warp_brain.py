"""Fixed-21 StreamDNA. Inputs, actions and all resident state are float32."""

import runtime  # noqa: F401  (isolate caches before importing Warp or NumPy)
import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False, "max_unroll": 4})
A = wp.array2d(dtype=float)
I = wp.array2d(dtype=int)
T = wp.array3d(dtype=float)
S = wp.array4d(dtype=float)
V12 = wp.types.vector(12, wp.float32)
V8 = wp.types.vector(8, wp.float32)


def decode(dna, mode):
    """Decode once at birth, using the precision of infant::Gene."""
    assert mode in ("A", "B") and dna.shape[1] in ((60,) if mode == "A" else (60, 61))
    b = 2 * np.tanh(0.5 * dna.astype("d").T)
    gate = lambda a: 0.5 + 0.5 * np.tanh(a)
    rho = 0.96 * gate(0.72 + b[45])
    rad = 1.035 + 0.39 * gate(b[52] - 0.26)
    angle = 0.19 + 0.65 * gate(b[53] - 0.15)
    extra = [
        0.00001 + 0.00044 * gate(b[28] - 0.6),
        0.01 + 0.28 * gate(b[29]),
        0.0004 + 0.022 * gate(b[30]),
        0.015 + 1.8 * gate(b[31] - 0.85),
        0.48 + 0.51 * gate(0.64 + b[34]),
        0.01 + 0.17 * gate(b[44] - 0.45),
        rho,
        np.sqrt(1 - rho * rho),
        0.18 + 1.64 * gate(b[46] - 0.45),
        0.006 * gate(b[47] - 0.55),
        0.002 + 0.056 * gate(b[48]),
        rad * np.cos(angle),
        rad * np.sin(angle),
        0.53 + 0.465 * gate(0.54 + b[54]),
        0.036 * b[55],
        0.004 + 0.09 * gate(b[58] - 0.45),
        0.6 * gate(b[59] - 0.64),
        0.20 + 0.78 * gate(b[60]) if len(b) == 61 else np.full(len(dna), 0.841345),
    ]
    return np.ascontiguousarray(np.vstack([b[:60], extra]), "f")


def prototypes(mode):
    c = np.zeros((8, 12), "f")
    H = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
    for k in range(8):
        a = 2 * np.pi * (k + 0.5) / 8
        if mode == "A":
            c[k, :2] = np.cos(a), np.sin(a)
            c[k, 2:6] = 0.105 * H[:, min(k, 7 - k)] * np.sign(np.sin(a))
            c[k, 6:10] = 0.055 * np.cos(np.arange(1, 5) * a)
        else:
            sign = 1 if k < 4 else -1
            c[k, :3] = sign * H[1:, k % 4] / np.sqrt(3)
            c[k, 3:7] = sign * 0.105 * H[:, k % 4]
    return c


@wp.func
def soft(x: float):
    return x / wp.sqrt(1.0 + x * x)


@wp.func
def gate(x: float):
    return 0.5 + 0.5 * wp.tanh(x)


@wp.func
def read(b: A, i: int, k: int, z: wp.vec4):
    return soft(
        b[k, i] * z[0] + b[k + 1, i] * z[1] + b[k + 2, i] * z[2] + b[k + 3, i] * z[3]
    )


@wp.func
def change(b: A, i: int, w: float, s: float, r: float, u: float, c: float, tau: float):
    z = wp.vec4()
    for j in range(4):
        k = 4 * j
        z[j] = soft(
            0.003 * b[k, i] * w
            + 0.075 * b[k + 1, i] * s
            + 0.16 * b[k + 2, i] * r
            + 12.0 * b[k + 3, i] * u
        )
    return wp.vec3(
        tau * (c * 0.038 * read(b, i, 16, z) - b[60, i] * w),
        tau * b[61, i] * (read(b, i, 20, z) - s),
        tau * b[62, i] * (read(b, i, 24, z) - r),
    )


# state layout is [component, ..., world]. flags = adapt, plastic.
@wp.kernel
def context(
    b: A,
    x: A,
    eps: A,
    flags: I,
    n: int,
    mode: int,
    cmd: A,
    ch: T,
    cen: T,
    osc: T,
    h: A,
    f: A,
):
    i = wp.tid()
    adapt = flags[0, i] != 0
    y = 3 * n
    d = 1.0 - x[y, i]
    a = V12()
    a[0] = x[y + 11, i]
    a[1] = x[y + 12, i]
    v = x[y + 7, i] * a[0] + x[y + 8, i] * a[1]
    offset = int(2)
    scale = float(7.0)
    sm = float(8.0)
    loss = float(1.0)
    if mode == 1:
        offset = 3
        for j in range(3):
            a[j] = cmd[j, i]
        v = cmd[3, i]
        loss = cmd[4, i]
        scale = 1.0
        sm = 1.0
    a[offset] = 0.35 * x[y + 1, i]
    a[offset + 1] = 0.35 * x[y + 2, i]
    for j in range(6):
        a[offset + 2 + j] = 0.2 * x[y + 4 + j, i]
    h[2, i] = wp.tanh(scale * b[56, i] * (v - h[0, i]) + 2.0 * b[57, i] * d)
    pool = float(0.0)
    noise = float(0.0)
    for j in range(n):
        if adapt:
            u = 0.68 * ch[1, j, i] - ch[0, j, i]
            delta = x[j, i] - ch[0, j, i]
            power = ch[2, j, i] + b[65, i] * (u * u - ch[2, j, i])
            cross = ch[3, j, i] + b[65, i] * (u * delta - ch[3, j, i])
            ch[2, j, i] = power
            ch[3, j, i] = cross
            ch[4, j, i] = soft(3.0 * cross / (power + 0.000025))
            ch[0, j, i] = x[j, i]
            ch[1, j, i] = x[2 * n + j, i]
            ch[5, j, i] = b[66, i] * ch[5, j, i] + b[67, i] * eps[j, i]
        pool += ch[4, j, i]
        noise += ch[5, j, i]
    h[3, i] = pool / float(n)
    h[5, i] = loss
    if adapt:
        h[0, i] += b[75, i] * (v - h[0, i])
        h[1, i] += b[65, i] * (v - h[1, i])
    speed = soft(sm * h[1, i])
    tilt = soft(6.0 * d)
    h[4, i] = loss * 2.0 * gate(b[32, i] * speed + b[33, i] * tilt)
    target = 0.18 + 3.9 * gate(b[49, i] + b[50, i] * speed + b[51, i] * tilt)
    sn = b[72, i]
    if mode == 1 and adapt:
        sn += 0.04 * gate(b[39, i]) * loss * soft(noise / wp.sqrt(float(n)))
    top = float(-1.0e30)
    mu = V8()
    for k in range(8):
        dist = float(0.0)
        for j in range(offset + 8):
            e = a[j] - cen[k, j, i]
            dist += e * e
        mu[k] = -osc[k, 2, i] * dist
        top = wp.max(top, mu[k])
    total = float(0.0)
    for k in range(8):
        mu[k] = wp.exp(mu[k] - top)
        total += mu[k]
    for k in range(8):
        p = mu[k] / total
        re = osc[k, 0, i]
        im = osc[k, 1, i]
        osc[k, 0, i] += b[73, i] * (
            wp.tanh(b[71, i] * re - sn * im + b[74, i] * (p + x[y + 1, i])) - re
        )
        osc[k, 1, i] += b[73, i] * (
            wp.tanh(sn * re + b[71, i] * im + b[74, i] * (x[y + 2, i] - p)) - im
        )
        if adapt:
            osc[k, 2, i] += b[70, i] * p * (target - osc[k, 2, i])
            for j in range(offset + 8):
                cen[k, j, i] += b[69, i] * p * (a[j] - cen[k, j, i])
        f[2 * k, i] = p * osc[k, 0, i]
        f[2 * k + 1, i] = p * osc[k, 1, i]
    f[16, i] = x[y + 1, i]
    f[17, i] = x[y + 2, i]
    for j in range(3):
        f[18 + j, i] = 0.2 * x[y + 4 + j, i]


@wp.func
def mix(b: A, i: int, k: int, r: float, m: float):
    return gate(b[k, i] + b[k + 1, i] * r + b[k + 2, i] * m)


@wp.kernel
def fused(b: A, x: A, flags: I, n: int, ch: T, h: A, f: A, s: S, out: A):
    j, i = wp.tid()
    r = ch[4, j, i]
    mean = h[3, i]
    m = 0.12 + 2.48 * mix(b, i, 35, r, mean)
    sigma = h[5, i] * (0.012 + 0.203 * mix(b, i, 38, r, mean))
    p = 0.02 + 1.98 * mix(b, i, 41, r, mean)
    xi = sigma * ch[5, j, i] if flags[0, i] != 0 else 0.0
    u = float(0.0)
    for k in range(21):
        w = s[0, j, k, i]
        u += w * f[k, i]
        if flags[1, i] != 0:
            trace = b[64, i] * s[3, j, k, i] + s[4, j, k, i]
            s[3, j, k, i] = trace
            s[4, j, k, i] = f[k, i] * xi
            a = s[1, j, k, i]
            c = s[2, j, k, i]
            dz = change(
                b, i, w, a, c, h[2, i] * p * trace, h[4, i], 1.0 if k < 16 else b[63, i]
            )
            s[0, j, k, i] = w + dz[0]
            s[1, j, k, i] = a + dz[1]
            s[2, j, k, i] = c + dz[2]
    out[j, i] = wp.tanh(m * u - b[76, i] * x[n + j, i] + xi)


@wp.kernel
def initialize(b: A, n: int, proto: A, ch: T, cen: T, osc: T):
    i = wp.tid()
    for j in range(n):
        ch[2, j, i] = 0.0004
        ch[3, j, i] = 0.0004
    for k in range(8):
        osc[k, 0, i] = 0.56
        osc[k, 2, i] = b[68, i]
        for j in range(12):
            cen[k, j, i] = proto[k, j]


class Brain:
    def __init__(self, W, n, mode):
        self.W, self.n, self.mode = W, n, mode
        self.proto = wp.array(prototypes(mode), dtype=float)

        def alloc(*dims, dtype=float):
            return wp.zeros((*dims, W), dtype=dtype)

        self.b = alloc(78)
        self.x = alloc(3 * n + 14)
        self.eps = alloc(n)
        self.flags = alloc(2, dtype=int)
        self.cmd = alloc(5)
        self.ch = alloc(6, n)
        self.cen = alloc(8, 12)
        self.osc = alloc(8, 3)
        self.h = alloc(6)
        self.f = alloc(21)
        self.syn = alloc(5, n, 21)
        self.out = alloc(n)

    def birth(self, dna):
        assert len(dna) == self.W and dna.dtype == np.float32 and np.isfinite(dna).all()
        self.b.assign(decode(dna, self.mode))
        for a in (self.ch, self.osc, self.h, self.syn, self.out):
            a.zero_()
        wp.launch(
            initialize,
            self.W,
            [self.b, self.n, self.proto, self.ch, self.cen, self.osc],
        )

    def tick(self):
        wp.launch(
            context,
            self.W,
            [
                self.b,
                self.x,
                self.eps,
                self.flags,
                self.n,
                int(self.mode == "B"),
                self.cmd,
                self.ch,
                self.cen,
                self.osc,
                self.h,
                self.f,
            ],
        )
        wp.launch(
            fused,
            (self.n, self.W),
            [
                self.b,
                self.x,
                self.flags,
                self.n,
                self.ch,
                self.h,
                self.f,
                self.syn,
                self.out,
            ],
        )

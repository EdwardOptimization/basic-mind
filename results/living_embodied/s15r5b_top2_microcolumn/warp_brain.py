"""Factorial StreamDNA. Inputs, actions and all resident state are float32."""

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


def decode(dna, arm):
    """Decode once at birth, using the precision of infant::Gene."""
    assert dna.shape == (len(arm),72)
    em = arm % 2
    gd = arm >= 2
    raw = 2 * np.tanh(0.5 * dna.astype("d").T)
    b = raw[:60].copy()
    b[56:60,gd]=raw[52:56,gd]
    b[52:56,gd]=0
    dyn=raw[56:68].copy()
    dyn[4:10] *= .5
    dyn[-2:]=.04+.94*(.5+.5*np.tanh(dyn[-2:]))
    dyn[:,~gd]=0
    gate = lambda a: 0.5 + 0.5 * np.tanh(a)
    rho = 0.96 * gate(0.72 + b[45])
    rad = 1.035 + 0.39 * gate(b[52, ~gd] - 0.26)
    angle = 0.19 + 0.65 * gate(b[53, ~gd] - 0.15)
    cs = np.zeros(len(arm))
    sn = cs.copy()
    cs[~gd] = rad * np.cos(angle)
    sn[~gd] = rad * np.sin(angle)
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
        cs,
        sn,
        0.53 + 0.465 * gate(0.54 + b[54]),
        0.036 * b[55],
        0.004 + 0.09 * gate(b[58] - 0.45),
        0.6 * gate(b[59] - 0.64),
        em,
        gd,
    ]
    extra = np.array(extra)
    extra[11:15, gd] = 0
    theta=(.15+3.85*gate(np.where(gd,raw[68],raw[60])))*em
    return np.ascontiguousarray(np.vstack([b, extra, dyn,theta]), "f")


def prototypes(mode):
    c = np.zeros((8, 12), "f")
    H = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
    for k in range(8):
        sign = 1 if k < 4 else -1
        c[k, :3] = sign * H[[2, 1, 3], k % 4] / np.sqrt(3)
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
    agc: T,
):
    i = wp.tid()
    adapt = flags[0, i] != 0
    grow = b[77, i] != 0.0
    general = b[78, i] != 0.0
    dyn = 32 if grow else 16
    y = 3 * n
    a = V12()
    offset = int(3)
    for j in range(3):
        a[j] = cmd[j, i]
    v = cmd[3, i]
    loss = float(1.0)
    sm = float(1.0)
    for j in range(8):
        raw = x[y + j + (1 if j < 2 else 2), i]
        a[3 + j] = raw * (0.35 if j < 2 else 0.2)
        if j < 5:
            f[dyn + j, i] = raw if j < 2 else a[3 + j]
    h[6, i] = 1.0
    h[2, i] = wp.tanh(b[56, i] * (v - h[0, i]))
    pool = float(0.0)
    noise = float(0.0)
    for j in range(n):
        if adapt:
            u = ch[1, j, i] - ch[0, j, i]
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
    if adapt:
        h[0, i] += b[75, i] * (v - h[0, i])
        h[1, i] += b[65, i] * (v - h[1, i])
    speed = soft(sm * h[1, i])
    h[5, i] = loss
    h[4, i] = 2.0 * gate(b[32, i] * speed)
    active = int(h[7,i]) if grow else 8
    nearest = float(1.e30)
    for k in range(active):
        dist = float(0.0)
        for j in range(offset + 8):
            e = a[j] - cen[k,j,i]
            dist += e*e
        nearest = wp.min(nearest,dist)
        val = -osc[k,2,i]*dist
        osc[k,3,i] = val
    if grow and adapt:
        if active > 0:
            h[8,i] = 0.95*h[8,i]+0.05*nearest
            h[9,i] = wp.max(0.0,h[9,i]-1.0)
        if active == 0 or (active < 16 and h[9,i] == 0.0 and h[8,i] > b[91,i]):
            for j in range(offset + 8):
                cen[active,j,i]=a[j]
            osc[active,0,i]=0.0 if general else 0.56
            osc[active,1,i]=0.0
            osc[active,2,i]=b[68,i]
            osc[active,3,i]=0.0
            active+=1
            h[8,i]=0.0
            h[9,i]=50.0
    h[7,i]=float(active)
    first = int(-1)
    second = int(-1)
    best = float(0.0)
    runner = float(0.0)
    for k in range(active):
        val = osc[k,3,i]
        if first < 0 or val > best:
            second = first
            runner = best
            first = k
            best = val
        elif second < 0 or val > runner:
            second = k
            runner = val
    w2 = wp.exp(runner-best) if second >= 0 else 0.0
    p1 = 1.0/(1.0+w2)
    p2 = w2/(1.0+w2)
    if active > 0:
        if p1 < 0.5 or p1*p1+p2*p2 < 0.499999 or (active>=2 and (second<0 or first==second or p2<=0.0)):
            agc[0,0,i]=1.0
    target = 0.18 + 3.9 * gate(b[49, i] + b[50, i] * speed)
    eta = 0.04 * gate(b[39, i]) * soft(noise / wp.sqrt(float(n))) if adapt else 0.0
    sn=b[72,i]+eta
    for k in range(active):
        p=p1 if k==first else (p2 if k==second else 0.0)
        osc[k,3,i]=p
        re=osc[k,0,i]
        im=osc[k,1,i]
        pitch=f[dyn,i]
        roll=f[dyn+1,i]
        if general:
            r0=b[79,i]*re+b[80,i]*im+b[83,i]*p+b[84,i]*pitch+b[85,i]*roll+eta
            r1=b[81,i]*re+b[82,i]*im+b[86,i]*p+b[87,i]*pitch+b[88,i]*roll-eta
            osc[k,0,i]=(1.0-b[89,i])*re+b[89,i]*wp.tanh(r0)
            osc[k,1,i]=(1.0-b[90,i])*im+b[90,i]*wp.tanh(r1)
        else:
            osc[k,0,i]+=b[73,i]*(wp.tanh(b[71,i]*re-sn*im+b[74,i]*(p+pitch))-re)
            osc[k,1,i]+=b[73,i]*(wp.tanh(sn*re+b[71,i]*im+b[74,i]*(roll-p))-im)
        if adapt and p>0.0:
            osc[k,2,i]+=b[70,i]*p*(target-osc[k,2,i])
            for j in range(offset+8):
                cen[k,j,i]+=b[69,i]*p*(a[j]-cen[k,j,i])
        f[2*k,i]=p*osc[k,0,i]
        f[2*k+1,i]=p*osc[k,1,i]


@wp.func
def mix(b: A, i: int, k: int, r: float, m: float):
    return gate(b[k, i] + b[k + 1, i] * r + b[k + 2, i] * m)


@wp.kernel
def fused(b: A, x: A, flags: I, n: int, ch: T, h: A, f: A, osc: T, s: S, out: A, energy: A):
    j, i = wp.tid()
    r = ch[4, j, i]
    mean = h[3, i]
    m = 0.12 + 2.48 * mix(b, i, 35, r, mean)
    w38 = mix(b, i, 38, r, mean)
    sigma = 0.012 + 0.203 * w38
    if flags[0, i] != 0:
        energy[j, i] += sigma * sigma
    p = 0.02 + 1.98 * mix(b, i, 41, r, mean)
    xi = sigma * ch[5, j, i] if flags[0, i] != 0 else 0.0
    u = float(0.0)
    dyn = 32 if b[77,i]!=0.0 else 16
    used = 2*int(h[7,i])
    for t in range(used+5):
        k = t if t<used else dyn+t-used
        pre = f[k,i]
        w = s[0, j, k, i]
        u += w * pre
        if flags[1, i] != 0:
            trace = b[64, i] * s[3, j, k, i] + s[4, j, k, i]
            s[3, j, k, i] = trace
            s[4, j, k, i] = pre * xi
            if k < dyn:
                if osc[k//2,3,i] == 0.0:
                    continue
            a = s[1, j, k, i]
            c = s[2, j, k, i]
            dz = change(
                b,
                i,
                w,
                a,
                c,
                h[2, i] * p * trace,
                h[4, i],
                1.0 if k < dyn else b[63, i],
            )
            s[0, j, k, i] = w + dz[0]
            s[1, j, k, i] = a + dz[1]
            s[2, j, k, i] = c + dz[2]
    out[j, i] = wp.tanh((m * u - b[76, i] * x[n + j, i]) + xi)


@wp.kernel
def initialize(b: A, n: int, proto: A, ch: T, cen: T, osc: T):
    i = wp.tid()
    for j in range(n):
        ch[2, j, i] = 0.0004
        ch[3, j, i] = 0.0004
    if b[77, i] != 0.0:
        return
    for k in range(8):
        osc[k, 0, i] = 0.0 if b[78,i]!=0.0 else 0.56
        osc[k, 2, i] = b[68, i]
        for j in range(12):
            cen[k, j, i] = proto[k, j]


class Brain:
    def __init__(self, W, n, mode):
        self.W, self.n, self.mode = W, n, mode
        self.proto = wp.array(prototypes(mode), dtype=float)

        def alloc(*dims, dtype=float):
            return wp.zeros((*dims, W), dtype=dtype)

        self.b = alloc(92)
        self.energy = alloc(n)
        self.x = alloc(3 * n + 14)
        self.eps = alloc(n)
        self.flags = alloc(2, dtype=int)
        self.cmd = alloc(5)
        self.ch = alloc(7, n)
        self.cen = alloc(16, 12)
        self.osc = alloc(16, 4)
        self.h = alloc(10)
        self.agc = alloc(2, 8 + n)
        self.f = alloc(37)
        self.syn = alloc(5, n, 37)
        self.out = alloc(n)

    def birth(self, dna, arm):
        assert len(dna) == self.W and dna.dtype == np.float32 and np.isfinite(dna).all()
        self.b.assign(decode(dna, arm))
        for a in (
            self.agc,
            self.cen,
            self.f,
            self.ch,
            self.osc,
            self.h,
            self.syn,
            self.out,
            self.energy,
        ):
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
                self.agc,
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
                self.osc,
                self.syn,
                self.out,
                self.energy,
            ],
        )

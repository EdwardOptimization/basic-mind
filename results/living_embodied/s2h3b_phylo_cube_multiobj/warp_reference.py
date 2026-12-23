"""Factorial StreamDNA. Inputs, actions and all resident state are float64."""

import runtime  # noqa: F401  (isolate caches before importing Warp or NumPy)
import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False, "max_unroll": 4})
A = wp.array2d(dtype=wp.float64)
I = wp.array2d(dtype=int)
T = wp.array3d(dtype=wp.float64)
S = wp.array4d(dtype=wp.float64)
V12 = wp.types.vector(12, wp.float64)
V8 = wp.types.vector(8, wp.float64)


def decode(dna, arm, capacity):
    """Decode once at birth, using the precision of infant::Gene."""
    assert dna.shape == (len(arm),72)
    assert not dna[:,71:].any()
    raw = 2 * np.tanh(0.5 * dna.astype("d").T)
    b = raw[:60].copy()
    b[56:60]=raw[52:56]
    b[52:56]=0
    b[48:51,arm>=0]=0
    dyn=raw[56:68].copy()
    dyn[4:10] *= .5
    dyn[-2:]=.04+.94*(.5+.5*np.tanh(dyn[-2:]))
    gate = lambda a: 0.5 + 0.5 * np.tanh(a)
    rho = 0.96 * gate(0.72 + b[45])
    extra = [
        0.00001 + 0.00044 * gate(b[28] - 0.6),
        0.01 + 0.28 * gate(b[29]),
        0.0004 + 0.022 * gate(b[30]),
        0.015 + 1.8 * gate(b[31] - 0.85),
        0.48 + 0.51 * gate(0.64 + b[34]),
        0.01 + 0.17 * gate(b[44] - 0.45),
        rho,
        np.sqrt(1 - rho * rho),
        np.where(arm>=0,0.18+3.9*gate(b[46]),0.18 + 1.64 * gate(b[46] - 0.45)),
        0.006 * gate(b[47] - 0.55),
        np.where(arm>=0,0.,0.002 + 0.056 * gate(b[48])),
        *[np.zeros(len(arm))]*4,
        0.004 + 0.09 * gate(b[58] - 0.45),
        arm>=0,
        arm>=0,
        np.zeros(len(arm)),
    ]
    extra = np.array(extra)
    est = np.array([.002+.148*gate(raw[68]),.96*gate(raw[69])])
    return np.ascontiguousarray(np.vstack([b, extra, dyn,est,np.ones(len(arm)),arm>=0,np.broadcast_to(capacity,len(arm)),.02+.38*gate(raw[70])]), "d")


@wp.func
def soft(x: wp.float64):
    return x / wp.sqrt(wp.float64(1.0) + x * x)

@wp.func
def gate(x: wp.float64):
    return wp.float64(0.5) + wp.float64(0.5) * wp.tanh(x)

@wp.func
def read(b: A, i: int, k: int, z: wp.vec4d):
    return soft(b[k, i] * z[0] + b[k + 1, i] * z[1] + b[k + 2, i] * z[2] + b[k + 3, i] * z[3])

@wp.func
def change(b: A, i: int, w: wp.float64, s: wp.float64, r: wp.float64, u: wp.float64, c: wp.float64, tau: wp.float64):
    z = wp.vec4d()
    for j in range(4):
        k = 4 * j
        z[j] = soft(wp.float64(0.003) * b[k, i] * w + wp.float64(0.075) * b[k + 1, i] * s + wp.float64(0.16) * b[k + 2, i] * r + wp.float64(12.0) * b[k + 3, i] * u)
    return wp.vec3d(tau * (c * wp.float64(0.038) * read(b, i, 16, z) - b[60, i] * w), tau * b[61, i] * (read(b, i, 20, z) - s), tau * b[62, i] * (read(b, i, 24, z) - r))

@wp.func_native('return copysign(log1p(fabs(x)),x);')
def symlog(x: wp.float64) -> wp.float64:
    ...

@wp.func
def relative(agc: T, j: int, i: int, s: wp.float64, adapt: bool, first: bool):
    mu = s if first else agc[0, j, i]
    var = wp.float64(0.0) if first else agc[1, j, i]
    if adapt:
        diff = s - mu
        mu += wp.float64(0.0005) * diff
        var += wp.float64(0.005) * (diff * diff - var)
    agc[0, j, i] = mu
    agc[1, j, i] = var
    return wp.float64(0.2) * symlog((s - mu) / (wp.sqrt(var) + wp.float64(1e-05)))

@wp.func
def anchored(agc: T, j: int, i: int, s: wp.float64, adapt: bool, first: bool):
    ms = s * s if first else agc[1, j, i]
    if adapt:
        ms += wp.float64(0.005) * (s * s - ms)
    agc[1, j, i] = ms
    return symlog(s / (wp.sqrt(ms) + wp.float64(1e-07)))
V24 = wp.types.vector(24, wp.float64)

@wp.func_native('\n    for(int i=1;i<8;++i) {\n      double v=x[i]; int j=i;\n      while(j && v<x[j-1]){x[j]=x[j-1]; --j;} x[j]=v;\n    }\n    return x;\n')
def sorted8(x: V8) -> V8:
    ...

@wp.func_native('\n    for(int i=1;i<n;++i) {\n      double v=x[i]; int j=i;\n      while(j && v<x[j-1]){x[j]=x[j-1]; --j;} x[j]=v;\n    }\n    double v=0; for(int i=0;i<n;++i)v+=x[i]; return v;\n')
def sum24(x: V24, n: int) -> wp.float64:
    ...

@wp.func
def dist2(a: V12, cen: T, k: int, i: int):
    d = wp.float64(wp.float64(0.0))
    for j in range(3):
        u = a[j] - cen[k, j, i]
        d += u * u
    terms = V8()
    for j in range(8):
        u = a[j + 3] - cen[k, j + 3, i]
        terms[j] = u * u
    terms = sorted8(terms)
    for j in range(8):
        d += terms[j]
    return d

@wp.kernel
def context(b: A, x: A, eps: A, flags: I, n: int, mode: int, cmd: A, ch: T, cen: T, osc: T, h: A, f: A, agc: T, f_slow: A):
    i = wp.tid()
    adapt = flags[0, i] != 0
    fixed = b[77, i] != wp.float64(0.0)
    obs_r = flags[2, i] != 0
    init_slow = h[16, i] == wp.float64(0.0)
    first_tick = init_slow and adapt
    h[16, i] = wp.float64(1.0)
    cap = int(b[95, i])
    dyn = 2 * (cap + int(b[93, i]))
    y = 4 * n
    a = V12()
    offset = int(3)
    urel = wp.vec3d()
    reward = wp.float64(wp.float64(0.0))
    err2 = wp.float64(wp.float64(0.0))
    for j in range(3):
        val = x[y + j, i]
        idx = 8 + n + j
        if b[76, i] != wp.float64(0.0):
            rs = anchored(agc, idx, i, val, adapt, first_tick)
            ro = anchored(agc, idx + 3, i, cmd[j, i], adapt, first_tick)
            urel[j] = wp.float64(0.2) * rs
            a[j] = wp.float64(0.45) * ro
            d = ro - rs
        else:
            urel[j] = relative(agc, idx, i, val, adapt, first_tick)
            scale = wp.sqrt(agc[1, idx, i]) + wp.float64(1e-05)
            a[j] = wp.float64(0.45) * symlog((cmd[j, i] - agc[0, idx, i]) / scale)
            d = symlog((cmd[j, i] - val) / scale)
        if obs_r:
            err2 += d * d
    reward = -wp.sqrt(err2 / wp.float64(3.0))
    vals = V8()
    avg = wp.float64(wp.float64(0.0))
    rms = wp.float64(wp.float64(0.0))
    for j in range(8):
        raw = x[y + 3 + j, i]
        a[3 + j] = relative(agc, j, i, raw, adapt, first_tick)
        f[dyn + j, i] = a[3 + j]
        vals[j] = a[3 + j]
    vals = sorted8(vals)
    for j in range(8):
        avg += vals[j]
        rms += vals[j] * vals[j]
    for j in range(11):
        prev = f_slow[j, i]
        a[j] = a[j] if init_slow else prev + wp.float64(0.04) * (a[j] - prev)
        f_slow[j, i] = a[j]
    in1 = avg * wp.float64(0.125)
    in2 = wp.sqrt(rms * wp.float64(0.125))
    diff_r = reward - h[0, i] if obs_r else wp.float64(0.0)
    pools = V24()
    colors = V24()
    for j in range(n):
        ch[6, j, i] = relative(agc, 8 + j, i, x[n + j, i], adapt, first_tick)
        if b[94, i] != wp.float64(0.0):
            ch[8, j, i] = relative(agc, 14 + n + j, i, x[3 * n + j, i], adapt, first_tick)
        if adapt:
            u = ch[1, j, i] - ch[0, j, i]
            delta = x[j, i] - ch[0, j, i]
            power = ch[2, j, i] + b[65, i] * (u * u - ch[2, j, i])
            cross = ch[3, j, i] + b[65, i] * (u * delta - ch[3, j, i])
            ch[2, j, i] = power
            ch[3, j, i] = cross
            ch[4, j, i] = soft(wp.float64(3.0) * cross / (power + wp.float64(2.5e-05)))
            ch[0, j, i] = x[j, i]
            ch[1, j, i] = x[2 * n + j, i]
            ch[5, j, i] = b[66, i] * ch[5, j, i] + b[67, i] * eps[j, i]
        pools[j] = ch[4, j, i]
        colors[j] = ch[5, j, i]
    pool = sum24(pools, n)
    noise = sum24(colors, n)
    h[3, i] = pool / wp.float64(n)
    grow = bool(True)
    active = int(h[7, i]) if grow else 8
    if cap > 0 and adapt:
        if active > 0:
            nearest = wp.float64(wp.float64(1e+30))
            for k in range(active):
                d2 = dist2(a, cen, k, i)
                nearest = wp.min(nearest, d2)
            h[14, i] = wp.float64(0.98) * h[14, i] + wp.float64(0.02) * wp.sqrt(nearest / wp.float64(11.0))
            h[15, i] = wp.max(h[15, i] - wp.float64(1.0), wp.float64(0.0))
        if active == 0 or (active < int(b[95, i]) and h[15, i] == wp.float64(0.0) and (h[14, i] > b[96, i])):
            for j in range(11):
                cen[active, j, i] = a[j]
            osc[active, 2, i] = b[68, i]
            active += 1
            h[14, i] = wp.float64(0.0)
            h[15, i] = wp.float64(100.0)
    for k in range(active):
        dist = dist2(a, cen, k, i)
        val = -osc[k, 2, i] * (wp.log(wp.sqrt(dist / wp.float64(11.0)) + wp.float64(0.02)) if grow else dist)
        osc[k, 3, i] = val
    h[7, i] = wp.float64(active)
    best = osc[0, 3, i]
    for k in range(1, active):
        best = wp.max(best, osc[k, 3, i])
    denom = wp.float64(wp.float64(0.0))
    for k in range(active):
        weight = wp.exp(osc[k, 3, i] - best)
        osc[k, 3, i] = weight
        denom += weight
    vt = h[17, i]
    ps = wp.float64(wp.float64(0.0))
    for k in range(active):
        prob = osc[k, 3, i] / denom
        osc[k, 3, i] = prob
        ps += prob
        vt += prob * osc[k, 4, i]
    if active > 0 and wp.abs(ps - wp.float64(1.0)) >= wp.float64(1e-06):
        h[9, i] = wp.float64(1.0)
    td = diff_r + b[92, i] * (vt - h[10, i])
    h[12, i] = td
    h[13, i] = reward
    if not obs_r and (td != b[92, i] * (vt - h[10, i]) or reward != wp.float64(0.0)):
        h[9, i] = wp.float64(1.0)
    h[10, i] = vt
    if adapt and flags[1, i] != 0:
        if b[93, i] != wp.float64(0.0):
            h[17, i] += b[91, i] * soft(td) - wp.float64(0.001) * b[91, i] * h[17, i]
        for k in range(active):
            lr = b[91, i] * osc[k, 3, i]
            osc[k, 4, i] += lr * soft(td) - wp.float64(0.001) * lr * osc[k, 4, i]
    col = wp.float64(wp.float64(0.0))
    h[2, i] = wp.tanh(b[56, i] * td)
    if adapt and obs_r:
        h[0, i] += b[75, i] * diff_r
        h[1, i] += b[65, i] * (reward - h[1, i])
    speed = soft(h[1, i])
    h[4, i] = wp.float64(2.0) * gate(b[32, i] * speed)
    target = wp.float64(wp.float64(0.0))
    if not fixed:
        target = wp.float64(0.18) + wp.float64(3.9) * gate(b[49, i] + b[50, i] * speed)
    eta = wp.float64(0.04) * gate(b[39, i]) * soft(noise / wp.sqrt(wp.float64(n))) if adapt else wp.float64(0.0)
    for j0 in range(active + int(b[93, i])):
        k = cap if j0 == active else j0
        p = wp.float64(1.0) if k == cap else osc[k, 3, i]
        re = osc[k, 0, i]
        im = osc[k, 1, i]
        r0 = b[79, i] * re + b[80, i] * im + b[83, i] * p + b[84, i] * in1 + b[85, i] * in2 + eta
        r1 = b[81, i] * re + b[82, i] * im + b[86, i] * p + b[87, i] * in1 + b[88, i] * in2 - eta
        osc[k, 0, i] = (wp.float64(1.0) - b[89, i]) * re + b[89, i] * wp.tanh(r0)
        osc[k, 1, i] = (wp.float64(1.0) - b[90, i]) * im + b[90, i] * wp.tanh(r1)
        col += wp.sqrt(p * (osc[k, 0, i] * osc[k, 0, i] + osc[k, 1, i] * osc[k, 1, i]) + wp.float64(1e-08))
        if adapt and k < cap:
            if not fixed:
                osc[k, 2, i] += b[70, i] * p * (target - osc[k, 2, i])
            for j in range(offset + 8):
                cen[k, j, i] += b[69, i] * p * (a[j] - cen[k, j, i])
        f[2 * k, i] = p * osc[k, 0, i]
        f[2 * k + 1, i] = p * osc[k, 1, i]
    h[11, i] = col * wp.float64(0.125)

@wp.func
def mix(b: A, i: int, k: int, r: wp.float64, m: wp.float64):
    return gate(b[k, i] + b[k + 1, i] * r + b[k + 2, i] * m)

@wp.kernel
def fused(b: A, x: A, flags: I, n: int, ch: T, h: A, f: A, osc: T, s: S, out: A, energy: A, work: A):
    j, i = wp.tid()
    r = ch[4, j, i]
    mean = h[3, i]
    m = wp.float64(0.12) + wp.float64(2.48) * mix(b, i, 35, r, mean)
    w38 = gate(b[38, i] + b[39, i] * r + b[40, i] * mean)
    sigma = wp.float64(0.215) * w38 if b[77, i] != wp.float64(0.0) else wp.float64(0.012) + wp.float64(0.203) * w38
    if flags[0, i] != 0:
        energy[j, i] += sigma * sigma
    p = wp.float64(0.02) + wp.float64(1.98) * mix(b, i, 41, r, mean)
    xi = sigma * ch[5, j, i] if flags[0, i] != 0 else wp.float64(0.0)
    u = wp.float64(wp.float64(0.0))
    cap = int(b[95, i])
    dyn = 2 * (cap + int(b[93, i]))
    limit = dyn + 9 + int(b[94, i])
    remodel = wp.float64(wp.float64(0.0))
    for k in range(dyn):
        u += s[0, j, k, i] * f[k, i]
    terms = V8()
    for l in range(8):
        terms[l] = s[0, j, dyn + l, i] * f[dyn + l, i]
    terms = sorted8(terms)
    for l in range(8):
        u += terms[l]
    u += s[0, j, dyn + 8, i] * ch[6, j, i]
    if b[94, i] != wp.float64(0.0):
        u += s[0, j, dyn + 9, i] * ch[8, j, i]
    act = wp.tanh(m * u + xi)
    out[j, i] = act
    post = act - ch[7, j, i]
    if flags[0, i] != 0:
        ch[7, j, i] += b[65, i] * post
    fluct = post if b[78, i] != wp.float64(0.0) else xi
    if flags[1, i] != 0:
        for k in range(limit):
            pre = ch[6, j, i] if k == dyn + 8 else ch[8, j, i] if k == dyn + 9 else f[k, i]
            w = s[0, j, k, i]
            trace = b[64, i] * s[3, j, k, i] + s[4, j, k, i]
            s[3, j, k, i] = trace
            s[4, j, k, i] = pre * fluct
            a = s[1, j, k, i]
            c = s[2, j, k, i]
            dz = change(b, i, w, a, c, h[2, i] * p * trace, h[4, i], osc[wp.min(k // 2, 63), 3, i] if k < 2 * cap else b[63, i])
            s[0, j, k, i] = w + dz[0]
            remodel += wp.abs(s[0, j, k, i] - w)
            s[1, j, k, i] = a + dz[1]
            s[2, j, k, i] = c + dz[2]
    work[j, i] = remodel
    work[n + j, i] = (sigma * sigma if flags[0, i] != 0 else wp.float64(0.0)) + wp.float64(0.05) * act * act

@wp.kernel
def account(n: int, h: A, work: A, cost: A, b: A):
    i = wp.tid()
    x = wp.float64(wp.float64(0.0))
    y = wp.float64(wp.float64(0.0))
    for j in range(n):
        x += work[j, i]
        y += work[n + j, i]
    cost[5, i] = x / wp.float64(n)
    cost[2, i] = x / wp.float64(n * (2 * (int(b[95, i]) + int(b[93, i])) + 9 + int(b[94, i])))
    cost[3, i] = y / wp.float64(n)
    cost[4, i] = h[11, i] + wp.float64(40.0) * cost[2, i] + wp.float64(12.0) * cost[3, i]
    total = wp.float64(0.7) + cost[4, i]
    if not wp.isfinite(total) or total < wp.float64(0.7):
        h[9, i] = wp.float64(1.0)
    cost[0, i] = total
    cost[1, i] += total

@wp.kernel
def initialize(b: A, n: int, proto: A, ch: T, cen: T, osc: T):
    i = wp.tid()
    for j in range(n):
        ch[2, j, i] = wp.float64(0.0004)
        ch[3, j, i] = wp.float64(0.0004)
class Brain:
    def __init__(self, W, n, mode):
        self.W, self.n, self.mode = W, n, mode
        self.proto = wp.zeros((1,1),dtype=wp.float64)

        def alloc(*dims, dtype=wp.float64):
            return wp.zeros((*dims, W), dtype=dtype)

        self.b = alloc(97)
        self.cost=alloc(6)
        self.work=alloc(2*n)
        self.energy = alloc(n)
        self.x = alloc(4 * n + 11)
        self.eps = alloc(n)
        self.flags = alloc(3, dtype=int)
        self.cmd = alloc(5)
        self.ch = alloc(9, n)
        self.cen = alloc(64, 12)
        self.osc = alloc(65, 5)
        self.h = alloc(18)
        self.agc = alloc(2, 14 + 2*n)
        self.f = alloc(76)
        self.f_slow = alloc(11)
        self.syn = alloc(5, n, 76)
        self.out = alloc(n)

    def birth(self, dna, arm, capacity=16):
        assert len(dna) == self.W and dna.dtype == np.float32 and np.isfinite(dna).all()
        self.b.assign(decode(dna, arm, capacity))
        for a in (
            self.cost, self.work,
            self.agc,
            self.f_slow,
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
                self.f_slow,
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
                self.energy, self.work,
            ],
        )
        wp.launch(account,self.W,[self.n,self.h,self.work,self.cost,self.b])

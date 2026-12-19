from controllers import t, D, mv, cat


class Cortex:
    def __init__(self, A, B, configs, interrupt):
        self.depth = t.zeros_like(A[..., 0])
        for _ in range(A.size(-1) - 1):
            self.depth = mv(A, self.depth + 1)
        tensor = lambda x: t.tensor(x, device=D, dtype=t.float32)
        self.T = int(configs[0][0])
        assert all(c[0] == self.T for c in configs)
        (
            _,
            self.lr,
            self.lu,
            self.safe,
            self.pen,
            self.cur,
            ridge,
            self.bad,
            self.high,
        ) = tensor(configs).T[:, :, None]
        self.enabled = tensor(interrupt)[:, None, None].bool()
        self.center = tensor([1.0, 16.0, 2.0, 0.0])
        self.radius = tensor([0.25, 2.0, 0.4, 0.1])
        self.psi = self.center.expand(len(configs), B, 4).clone()
        self.dx = self.psi[..., 0] * 0
        self.offset = self.dx.clone()
        self.g = t.ones(*self.dx.shape, A.size(-1), device=D)
        self.red, self.pain, self.surp, self.cool = [self.g * 0 for _ in range(4)]
        self.P = (
            t.eye(11, device=D).expand(*self.dx.shape, 11, 11) / ridge[..., None, None]
        )
        self.W = t.zeros(*self.dx.shape, 11, 2, device=D)
        self.time = t.arange(1, 7, device=D)[:, None, None, None] * 0.02

    def state(self):
        return [
            self.psi,
            self.g,
            self.red,
            self.pain,
            self.surp,
            self.cool,
            self.P,
            self.W,
            self.offset,
            self.dx,
        ]

    @t.no_grad()
    def target(self, i):
        a, w, h, c = self.psi.unbind(-1)
        return (
            self.g
            * a[..., None]
            * (
                (self.time + i * 0.02) * w[..., None]
                + self.offset[..., None]
                - h[..., None] * self.depth
            ).sin()
            + c[..., None]
        )

    def phi(self, p):
        x = (p - self.center) / self.radius
        h = p[..., 2:3]
        return cat(t.ones_like(h), x, x.square(), h.sin(), h.cos())

    @t.no_grad()
    def observe(self, i, dx, r, m, noise, frozen):
        k = slice(None, -1 if frozen else None)
        self.dx[k] += dx[k]
        self.red[k] += r[k]
        self.pain[k] = (self.pain[k] + 1) * r[k]
        self.surp[k] = (self.surp[k] + 1) * (m[k] > self.high[k, ..., None])
        end = (i + 1) % self.T == 0
        bad = (self.pain >= 14) | (self.surp >= 4)
        if end:
            bad |= self.red > self.T * self.bad[..., None]
        fire = bad & self.enabled & (self.cool <= 0)
        if frozen:
            fire[-1] = False
        self.cool[k] = t.where(fire[k], self.T, (self.cool[k] - 1).clamp_min(0))
        self.g[k] = t.where(
            fire[k],
            (0.55 * self.g[k]).clamp_min(0.1),
            (self.g[k] + 0.0008).clamp_max(1),
        )
        alarm = fire.any(-1)
        self.P[k] *= 1 + 0.3 * alarm[k, ..., None, None]
        self.fire = fire.float()
        self.errors = t.zeros_like(self.W[..., 0, :])
        self.peak = self.dx.new_zeros(())
        done = t.zeros_like(self.dx)
        if end:
            done[k] = 1
            x = self.phi(self.psi[k])
            y = t.stack(
                [self.dx[k] / (0.02 * self.T), self.red[k].mean(-1) / self.T], -1
            )
            err = y - mv(self.W[k].mT, x)
            self.errors[k] = err.abs()
            px = mv(self.P[k], x)
            gain = px / (1 + (px * x).sum(-1, True))
            self.W[k] += gain.unsqueeze(-1) * err.unsqueeze(-2)
            self.P[k] -= gain.unsqueeze(-1) * px.unsqueeze(-2)
            self.P[k] = (self.P[k] + self.P[k].mT) * 0.5
            p = self.center + self.radius * noise
            X = self.phi(p)
            v, red = (X @ self.W[k]).unbind(-1)
            sigma = ((X @ self.P[k]) * X).sum(-1).clamp_min(0).sqrt()
            score = (
                v
                + self.cur[k, ..., None] * sigma
                - self.pen[k, ..., None]
                * (red - self.safe[k, ..., None]).relu().square()
            )
            self.peak = score.abs().amax()
            idx = score.argmax(-1)
            new = (
                p.expand(len(idx), -1, -1, -1)
                .gather(2, idx[..., None, None].expand(-1, -1, 1, 4))
                .squeeze(2)
            )
            if getattr(self, "standing", False):
                new[-1] = self.center
            self.offset[k] += (self.psi[k, ..., 1] - new[..., 1]) * (i + 1) * 0.02
            self.psi[k] = new
            self.dx[k] = 0
            self.red[k] = 0
        return alarm.float(), done


def candidates(B):
    return t.rand(B, 128, 4, device=D) * 2 - 1
class Zero(Cortex):
    def __init__(self,A,B,configs,standing=False):
        super().__init__(A,B,configs,[1]*len(configs))
        self.center=self.psi.new_tensor([.75,13.,0.,0.])
        self.radius=self.psi.new_tensor([.55,7.,3.141592653589793,.25])
        self.psi[:]=self.center
        self.standing=standing

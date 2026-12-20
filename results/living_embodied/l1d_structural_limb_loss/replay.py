from postnatal_dna import *
import copy, sys

sys.path.insert(0, "../../self_practicing_mind/g2_meta_local_dna")
import dna
from torch import nn

G = "../../self_practicing_mind/g2_meta_local_dna/raw/evolved_dna.pt"


def mlp(n, m, h):
    return nn.Sequential(
        nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, m)
    )


class Meta:
    def __init__(self, net, lr):
        self.net = net
        self.lr = lr
        self.p = torch.load(G, map_location="cpu").flatten()
        self.h = torch.zeros(sum(w.numel() for w in net.parameters()), 3)

    @torch.no_grad()
    def step(self):
        w = nn.utils.parameters_to_vector(self.net.parameters())
        g = nn.utils.parameters_to_vector([x.grad for x in self.net.parameters()])
        w, self.h = dna.step(self.p, w, g, self.h, torch.tensor(1.0), self.lr)
        nn.utils.vector_to_parameters(w, self.net.parameters())


class TD:
    def __init__(self, s, meta, lr):
        torch.manual_seed(s)
        self.r = np.random.default_rng(900 + s)
        self.meta = meta
        self.actor = mlp(38, 8, 128)
        self.actor.load_state_dict(D["actor"])
        if meta:
            self.actor.requires_grad_(False)
            self.mod = nn.Linear(128, 8)
            nn.init.zeros_(self.mod.weight)
            nn.init.zeros_(self.mod.bias)
        else:
            self.mod = self.actor
        self.q = nn.ModuleList([mlp(46, 1, 64) for _ in range(2)])
        self.q.load_state_dict(D["qs"])
        self.qt = copy.deepcopy(self.q)
        self.mt = copy.deepcopy(self.mod)
        self.ao = (
            Meta(self.mod, lr)
            if meta
            else torch.optim.AdamW(self.mod.parameters(), lr=0.0001)
        )
        self.qo = (
            Meta(self.q, lr * 3)
            if meta
            else torch.optim.AdamW(self.q.parameters(), lr=0.0003)
        )
        self.buf = torch.empty(16500, 85)
        self.n = 0
        self.steps = 0

    def policy(self, x, m):
        if not self.meta:
            return m(x).tanh()
        h = self.actor[:4](x)
        return (self.actor[4](h) + m(h * 0.25)).tanh()

    @torch.no_grad()
    def act(self, x, on, probe=False):
        if not on:
            return np.tanh(trunk(x)[1])
        v = self.policy(torch.from_numpy(x), self.mod).numpy()
        return v if probe else np.clip(v + self.r.normal(0, 0.18, 8), -1, 1).astype("f")

    def learn(self, x, u, r, y):
        self.buf[self.n] = torch.from_numpy(np.concatenate((x, u, [r], y)).astype("f"))
        self.n += 1
        if self.n < 128 or self.n % 8:
            return
        self.steps += 1
        a, b, c, d = self.buf[torch.randint(self.n, (64,))].split([38, 8, 1, 38], 1)
        with torch.no_grad():
            z = torch.cat(
                (
                    d,
                    (
                        self.policy(d, self.mt)
                        + (0.15 * torch.randn_like(b)).clamp(-0.35, 0.35)
                    ).clamp(-1, 1),
                ),
                1,
            )
            target = c + 0.97 * torch.minimum(*[q(z) for q in self.qt])
        loss = sum((q(torch.cat((a, b), 1)) - target).square().mean() for q in self.q)
        self.q.zero_grad()
        loss.backward()
        self.qo.step()
        if self.steps % 2 == 0:
            self.mod.zero_grad()
            (-self.q[0](torch.cat((a, self.policy(a, self.mod)), 1)).mean()).backward()
            self.ao.step()
            with torch.no_grad():
                for t, n in [(self.mt, self.mod), (self.qt, self.q)]:
                    for i, j in zip(t.parameters(), n.parameters()):
                        i.lerp_(j, 0.01)

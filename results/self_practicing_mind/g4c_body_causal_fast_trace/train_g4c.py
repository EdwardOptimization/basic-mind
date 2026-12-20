from brain import *
from envs_3d import *
import multiprocessing as mp, csv, time, os

torch.set_num_threads(1)
B, T, L, W, IT = 9, 400, 20, 9, 80


def std(it):
    return 0.45 - 0.13 * it / (IT - 1)


@torch.no_grad()
def rollout(args):
    weights, i, it, w = args
    n = 6 + 2 * (it % 2)
    base = (30000 if weights else 10000) + it * W * B + w * B
    env = [Env(base + j, n, T) for j in range(B)]
    rng = np.random.default_rng(base)
    obs = [a.obs() for a in env]

    def velocity():
        return np.stack([torso(a) for a in env])

    vel = velocity()
    d = torch.zeros(B, 6)
    if weights:
        net = Brain(i)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        f = net.init(B, n)
    data = []
    for t in range(T):
        x, g = [torch.from_numpy(np.stack(v)) for v in zip(*obs)]
        eps = torch.from_numpy(rng.standard_normal((B, n)).astype("f"))
        row = [x, g, d]
        if weights:
            mu, v, _, _, _, _, nf = net(x, g, d, f)
            act = mu + std(it) * eps
            row.extend([f, mu, v, act])
            f = nf
        else:
            act = 0.65 * eps
        obs = [a.step(u) for a, u in zip(env, act.tanh().numpy())]
        new = velocity()
        d = torch.from_numpy(new - vel)
        vel = new
        data.append(
            row
            + [
                torch.tensor([a.score for a in env], dtype=torch.float32),
                torch.from_numpy(np.stack([o[0][:, 2] for o in obs])),
                d,
            ]
        )
    return [torch.stack(i).numpy() for i in zip(*data)]


def collect(pool, net, i, it):
    weights = (
        {k: v.detach().numpy() for k, v in net.state_dict().items()} if net else None
    )
    rows = pool.map(rollout, [(weights, i, it, w) for w in range(W)])
    return [torch.from_numpy(np.concatenate(a, 1)) for a in zip(*rows)]


def step(loss, net, opt):
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()


def pretrain(pool, net, i, log, sets):
    opt = torch.optim.Adam(net.parameters(), lr=0.012)
    rng = np.random.default_rng(43)
    for it in range(501):
        test = it % 25 == 0
        x, g, d, _, y, z = sets[2 if test else it % 2]
        s = 0 if test else rng.integers(T - 96)
        k = 0 if test else rng.integers(W * B - 16)
        x, g, d, y, z = [a[s : s + 96, k : k + 16] for a in [x, g, d, y, z]]
        _, h, p, b, q = net.traces(x, g, d, net.init(*x.shape[1:3]))
        j = (p - y).square().mean()
        l = (q - z).square().mean() if net.body else torch.tensor(0.0)
        if not test:
            step(j + l, net, opt)
        else:
            print("A", i, it, j.item(), l.item(), flush=True)
        log.writerow(
            [
                "validation" if test else "A",
                ARMS[i],
                it,
                j.item(),
                l.item() if net.body else "",
                "",
            ]
        )


def update(net, opt, i, it, data):
    x, g, d, f, old, v, u, r, y, z = data
    adv = r - v
    adv[:-1] += 0.99 * v[1:]
    for t in range(T - 2, -1, -1):
        adv[t] += 0.99 * 0.97 * adv[t + 1]
    ret = v + adv
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)

    def chunk(a):
        return a.reshape(T // L, L, -1, *a.shape[2:]).transpose(0, 1).flatten(1, 2)

    batch = list(map(chunk, [x, g, d, f, old, u, y, z, adv, ret]))
    j = l = None
    for epoch in range(3):
        for idx in torch.randperm(batch[0].size(1)).chunk(12):
            x, g, d, f, old, u, y, z, a, b = [p[:, idx] for p in batch]
            mu, v, p, _, q, _, _ = net(x, g, d, f[0])
            ratio = (
                (((old - u) ** 2 - (mu - u) ** 2).sum(-1) / (std(it) ** 2 * 2))
                .clamp(-12, 12)
                .exp()
            )
            loss = (
                -torch.minimum(a * ratio, a * ratio.clamp(0.8, 1.2)).mean()
                + 0.25 * (v - b).square().mean()
            )
            if net.fast:
                j = (p - y).square().mean()
                loss = loss + 2 * j
            if net.body:
                l = (q - z).square().mean()
                loss = loss + 2 * l
            step(loss, net, opt)
    return [a.item() if a is not None else "" for a in (j, l, r.mean())]


if __name__ == "__main__":
    assert not os.path.exists("frozen.json")
    with mp.Pool(W) as pool, open("results/train_curve.csv", "x", buffering=1) as out:
        log = csv.writer(out)
        log.writerow(["phase", "arm", "iteration", "joint", "body", "reward"])
        sets = [collect(pool, None, 0, it) for it in range(3)]
        for i in range(3):
            torch.manual_seed(872)
            net = Brain(i)
            if not i:
                torch.save(net.state_dict(), FILES[3])
            if net.fast:
                pretrain(pool, net, i, log, sets)
            opt = torch.optim.Adam(net.parameters(), lr=0.0015)
            torch.manual_seed(777)
            for it in range(IT):
                vals = update(net, opt, i, it, collect(pool, net, i, it))
                log.writerow(["B", ARMS[i], it, *vals])
                print(i, it, vals, time.time(), flush=True)
            torch.save(net.state_dict(), FILES[i])

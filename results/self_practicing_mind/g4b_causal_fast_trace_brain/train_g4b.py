from brain import *
from envs_3d import *
import multiprocessing as mp, csv, time, os

torch.set_num_threads(1)
B, T, L = 4, 400, 20
W = 6
IT = 240


@torch.no_grad()
def rollout(args):
    weights, i, it, w = args
    n = 6 + 2 * (it % 2)
    base = (30000 if weights else 10000) + it * W * B + w * B
    env = [Env(base + j, n, T) for j in range(B)]
    rng = np.random.default_rng(base)
    obs = [a.obs() for a in env]
    if weights:
        net = Brain(i != 2)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        f = net.init(B, n)
    data = []
    for t in range(T):
        x, g = [torch.from_numpy(np.stack(v)) for v in zip(*obs)]
        eps = torch.from_numpy(rng.standard_normal((B, n)).astype("f"))
        if weights:
            mu, v, _, _, nf = net(x, g, f)
            act = mu + 0.32 * eps
            row = [x, g, f, mu, v, act]
            f = nf
        else:
            act = 0.65 * eps
            row = [x]
        obs = [a.step(u) for a, u in zip(env, act.tanh().numpy())]
        data.append(
            row
            + [
                torch.tensor([a.score for a in env], dtype=torch.float32),
                torch.from_numpy(np.stack([o[0][:, 2] for o in obs])),
            ]
        )
    return [torch.stack(i).numpy() for i in zip(*data)]


def collect(pool, net, i, it):
    weights = (
        {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        if net
        else None
    )
    rows = pool.map(rollout, [(weights, i, it, w) for w in range(W)])
    return [torch.from_numpy(np.concatenate(a, 1)) for a in zip(*rows)]


def sequence(net, x, f):
    states = []
    for a in x.unbind():
        f = net.advance(a, f)
        states.append(f)
    return torch.stack(states)


def step(loss, net, opt):
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()


def pretrain(pool, net, log):
    opt = torch.optim.Adam(net.parameters(), lr=0.012)
    sets = [collect(pool, None, 0, it) for it in range(4)]
    for it in range(160):
        x, _, y = sets[it % 4]
        s = np.random.randint(0, T - 64)
        x = x[s : s + 64, :12]
        y = y[s : s + 64, :12]
        f = sequence(net, x, net.init(*x.shape[1:3]))
        h = net.read(f).squeeze(-1)
        p = net.base(x[..., :2]).squeeze(-1) + (h @ x[..., 4, None]).squeeze(-1)
        loss = (p - y).square().mean()
        step(loss, net, opt)
        log.writerow(["A", ARMS[0], it, loss.item(), ""])
        if it % 20 == 0:
            print("A", it, loss.item(), time.time(), flush=True)


def update(net, opt, i, data):
    x, g, f, old, v, u, r, y = data
    adv = r - v
    adv[:-1] += 0.99 * v[1:]
    for t in range(T - 2, -1, -1):
        adv[t] += 0.99 * 0.97 * adv[t + 1]
    ret = v + adv
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)

    def chunk(a):
        return a.reshape(T // L, L, -1, *a.shape[2:]).transpose(0, 1).flatten(1, 2)

    batch = list(map(chunk, [x, g, f, old, u, y, adv, ret]))
    for epoch in range(3):
        for idx in torch.randperm(batch[0].size(1)).chunk(6):
            x, g, f, old, u, y, a, b = [z[:, idx] for z in batch]
            if net.fast:
                f = sequence(net, x, f[0])
            mu, v, p, _ = net.heads(x, g, f)
            ratio = (
                (((old - u) ** 2 - (mu - u) ** 2).sum(-1) / (0.32**2 * 2))
                .clamp(-12, 12)
                .exp()
            )
            loss = (
                -torch.minimum(a * ratio, a * ratio.clamp(0.8, 1.2)).mean()
                + 0.25 * (v - b).square().mean()
            )
            if i == 0:
                mse = (p - y).square().mean()
                loss = loss + 2 * mse
            step(loss, net, opt)
    return mse.item() if i == 0 else "", r.mean().item()


if __name__ == "__main__":
    assert not os.path.exists("frozen.json")
    np.random.seed(43)
    with mp.Pool(W) as pool, open("results/train_curve.csv", "w", buffering=1) as out:
        log = csv.writer(out)
        log.writerow(["phase", "arm", "iteration", "mse", "reward"])
        for i in range(3):
            torch.manual_seed(872)
            net = Brain(i != 2)
            if i == 0:
                torch.save(net.state_dict(), FILES[3])
                pretrain(pool, net, log)
            opt = torch.optim.Adam(net.parameters(), lr=0.002)
            for it in range(IT):
                loss, reward = update(net, opt, i, collect(pool, net, i, it))
                log.writerow(["B", ARMS[i], it, loss, reward])
                print(i, it, loss, reward, time.time(), flush=True)
            torch.save(net.state_dict(), FILES[i])

import time, hashlib, json, multiprocessing as mp
from pathlib import Path
from brain import *
from envs_3d import *

ARMS = [
    "G3b-InnateFast",
    "G3b-NoFastTrace",
    "G3b-RandomBrain",
    "Online-Scratch",
    "Passive",
]
SUITES = ["Unseen-InRange", "Alien5-5DOF", "Spider10-10DOF"]
FILES = ["innate_fast", "no_fast_trace", "random_brain", "random_brain"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(net):
    return hashlib.sha256(
        b"".join(a.detach().numpy().tobytes() for a in net.parameters())
    ).hexdigest()


def load(i):
    net = Brain(i != 1)
    net.load_state_dict(
        torch.load("raw/" + FILES[i] + ".pt", map_location="cpu", weights_only=True)
    )
    return net.requires_grad_(i == 3).eval()


def tasks():
    return [
        (seed, n, i)
        for seed in range(101, 111)
        for n in [6, 8, 5, 10]
        for i in range(5)
    ]


def path(seed, n, i):
    return f"raw/{seed}_{n}_{i}.npz"


def run(task, dev=False):
    seed, n, i = task
    key = 100000 * n + seed
    env = Env(key, n)
    x, g = env.obs()
    noise = np.random.default_rng(key + 9000).normal(size=(1000, 1, n)).astype("f")
    online = i == 3
    net = load(i) if i != 4 else None
    if net:
        before = digest(net)
        state = net.init(1, n)
        if online:
            opt = torch.optim.Adam(net.parameters(), lr=0.003)
            block = []
        else:
            for _ in range(12):
                net(torch.from_numpy(x[None]), torch.from_numpy(g[None]), state)
    rows = []
    with torch.set_grad_enabled(online):
        for t in range(1000):
            if net:
                X, G, Z = [torch.from_numpy(a) for a in (x[None], g[None], noise[t])]
                start = time.perf_counter_ns()
                mu, sd, state, v = net(X, G, state)
                raw = mu + sd * Z
                u = raw.tanh().detach().numpy()[0]
                elapsed = time.perf_counter_ns() - start
                f = state[0].detach().numpy()[0]
                sigma = sd.detach().numpy()[0]
            else:
                u = np.zeros(n, "f")
                elapsed = 0
                f = np.zeros((n, n, 4), "f")
                sigma = u
            goal = env.goal
            xn, gn, r = env.step(u, True)
            # command at t is scored against goal visible at t (training uses next observation at transitions)
            err = (env.actual - goal) / [0.3, 0.3, 0.09, 0.55, 0.55, 0.45, 0.45]
            r = float(gn[0] > 0.5) * np.exp(-np.mean(err**2))
            rows.append((x, g, u, r, gn[0], env.actual, env.log, f, sigma, elapsed))
            if online:
                lp = (-0.5 * ((raw.detach() - mu) / sd).square() - sd.log()).sum()
                block.append((lp, v, r))
                if len(block) == 20:
                    R = 0.0
                    loss = 0.0
                    for p, val, rew in reversed(block):
                        R = rew + 0.97 * R
                        loss = loss - p * (R - val.detach()) + 0.1 * (R - val).square()
                    opt.zero_grad()
                    (loss / 20).backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    state = tuple(a.detach() for a in state)
                    block = []
            x, g = xn, gn
    data = dict(
        zip(
            "x g u reward upright actual sub F sigma ns".split(),
            map(np.array, zip(*rows)),
        )
    )
    assert all(np.isfinite(a).all() for a in data.values())
    if net and not online:
        assert digest(net) == before
    if dev:
        return data
    np.savez(
        path(*task),
        **data,
        enc=env.enc,
        port=env.port,
        sign=env.sign,
        bad=env.bad,
        initial=before if net else "",
        final=digest(net) if net else "",
    )
    return task


if __name__ == "__main__":
    lock = json.load(open("frozen.json"))
    assert all(sha(p) == s for p, s in lock["sha256"].items())
    assert not any(Path(path(*a)).exists() for a in tasks())
    with mp.Pool(6) as pool:
        for task in pool.imap_unordered(run, tasks()):
            print(task, flush=True)

from models import *
import json, numpy as np, sys, hashlib
from pathlib import Path


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def train(seed, data, lr, steps, kind):
    t.manual_seed(seed)
    net = GraphWorldModel(1 if kind == "Hop1" else 2, kind != "NoZ").to(D)
    opt = t.optim.Adam(net.parameters(), lr=lr)
    gen = t.Generator(device=D).manual_seed(seed)
    log = []
    for i in range(steps):
        S, U, A = data[i % 3]
        j = t.randint(U.shape[1], (96,), generator=gen, device=D)
        start = t.randint(len(U) - 15, (96,), generator=gen, device=D)
        times = start + t.arange(17, device=D)[:, None]
        s = S[times, j]
        a = U[times[:-1], j]
        z = e = t.zeros_like(s[0])
        losses = []
        labels = (reflex(s[1:]) >= 0.5).float()
        for h in range(16):
            p, r = net(s[h], a[h], z, A)
            if net.fast:
                z = net.update(s[h], a[h], z, e)
            e = s[h + 1] - p
            l = e.square().mean((1, 2))
            post = (
                (times[h] >= len(U) // 2)
                & (times[h] < len(U) // 2 + 16)
                & (j < U.shape[1] // 2)
            )
            losses.append(
                (l * (1 + post.float())).mean()
                + 0.1 * fn.binary_cross_entropy_with_logits(r, labels[h])
            )
            if h % 4 == 0:
                # free rollout, no innovations
                x = p
                for m in range(h + 1, h + 4):
                    x, _ = net(x, a[m], z, A)
                losses.append(0.3 * (x - s[h + 4]).square().mean())
        loss = sum(losses) / 16
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        log.append(float(loss.detach()))
    return net.eval().requires_grad_(False), log


@t.no_grad()
def deploy(data, kind, hp=None, net=None):
    S, U, A = data
    online = Online(S[0], kind, hp) if net is None else None
    z = e = t.zeros_like(S[0])
    Z = [z]
    P = []
    R = []
    O = []
    label = (reflex(S[1:]) >= 0.5).float()
    for i, (s, a) in enumerate(zip(S, U)):
        assert not t.is_grad_enabled()

        def pred(x, u):
            return online.predict(x, u, A) if online else net(x, u, z, A)

        p, r = pred(s, a)
        P.append(p)
        R.append(r.clamp(0, 1) if kind == "RLS" else r.sigmoid())
        if i % 10 == 0 and i + 10 <= len(U):
            x = p
            for u in U[i + 1 : i + 10]:
                x, _ = pred(x, u)
            O.append(x)
        if online:
            online.learn(s, a, A, S[i + 1], label[i])
        elif net.fast and (kind != "Frozen" or i < 100):
            z = net.update(s, a, z, e)
            Z.append(z)
        elif net.fast:
            Z.append(z)
        e = S[i + 1] - p
    out = {k: t.stack(x) for k, x in zip("pro", [P, R, O])}
    if len(Z) > 1:
        out["z"] = t.stack(Z)
    assert all(t.isfinite(x).all() for x in out.values())
    return {k: x.cpu().numpy() for k, x in out.items()}


def suites():
    return (
        [(f"C{n}", n, "") for n in (2, 3, 4, 6, 8, 10)]
        + [("Y", 5, ""), ("Limbs", 7, "")]
        + [(f + str(n), n, f) for f in faults for n in (3, 6)]
    )


def save(path, d):
    np.savez("raw/" + path + ".npz", **d)


def signature(model):
    return hashlib.sha256(
        b"".join(x.cpu().numpy().tobytes() for x in model.parameters())
    ).hexdigest()


class Guard:
    def __init__(self, kind):
        self.calls = {}
        self.kind = kind

    def __enter__(self):
        self.old = []

        def hook(name, fn):
            self.calls[name] = 0

            def call(*a, **kw):
                self.calls[name] += 1
                assert self.kind == "BP"
                return fn(*a, **kw)

            return call

        for obj, key in [
            (t.Tensor, "backward"),
            (t.autograd, "backward"),
            (t.autograd, "grad"),
        ]:
            self.old.append((obj, key, getattr(obj, key)))
            setattr(obj, key, hook(obj.__name__ + "." + key, getattr(obj, key)))
        return self

    def __exit__(self, *args):
        for obj, key, fn in self.old:
            setattr(obj, key, fn)


B = Path("../b1_morph_soup_model")
base = json.loads((B / "frozen.json").read_text())
assert digest("soup_env.py") == digest(B / "soup_env.py") == base["sha"]["soup_env.py"]
assert t.get_default_dtype() == t.float32 and t.are_deterministic_algorithms_enabled()
assert not t.backends.cuda.matmul.allow_tf32 and not t.backends.cudnn.allow_tf32


@t.no_grad()
def residual(data, net, kind, hp, freeze=False):
    S, U, A = data
    m = Residual(S[0], net, kind, hp)
    P, R, O, W = [], [], [], [m.W]
    cov = []
    for i, (s, a) in enumerate(zip(S, U)):
        assert not t.is_grad_enabled()
        p, r = m.predict(s, a, A)
        P.append(p)
        R.append(r)
        if i % 10 == 0:
            v = p
            for u in U[i + 1 : i + 10]:
                v, _ = m.predict(v, u, A)
            O.append(v)
        if not freeze or i < 100:
            target = S[i + 1]
            label = (reflex(target) >= 0.5).float()
            m.learn(features(s, a, A), cat(target - p, (label - r)[..., None]))
            if hasattr(m, "P"):
                cov.append(t.isfinite(m.P).all())
        W.append(m.W)
    assert not cov or t.stack(cov).all()
    out = {k: t.stack(x).cpu().numpy() for k, x in zip("prow", [P, R, O, W])}
    assert all(np.isfinite(x).all() for x in out.values())
    return out


def dev():
    import itertools

    assert not Path("frozen.json").exists()
    grid = {
        "PriorN": list(
            itertools.product([0.05, 0.2, 0.5, 1.0], [0.001, 0.02], [0.01, 1.0])
        ),
        "PriorR": list(itertools.product([0.97, 0.995, 1.0], [0.1, 1.0, 10.0])),
    }
    with open("dev.jsonl", "x") as file:
        for seed in (1, 2):
            data = [sim(100 * seed + n, n, 384, 128, "train")[:3] for n in (2, 3, 4)]
            net, loss = train(seed, data, 0.003, 480, "NoZ")
            assert np.isfinite(loss).all()
            t.save(net.state_dict(), f"raw/dev{seed}.pt")
            for fault in ("", "train"):
                data = sim(10000 + seed + 10 * bool(fault), 3, 64, 200, fault)[:3]
                S = data[0].cpu().numpy()
                for k, hps in grid.items():
                    for hp in hps:
                        with Guard(k) as guard:
                            out = residual(data, net, k, hp)
                        rms = lambda x: float(np.sqrt(np.mean(x.astype(float) ** 2)))
                        e = out["p"] - S[1:]
                        scores = [rms(e), rms(out["o"] - S[10::10])]
                        if fault:
                            scores.append(rms(e[100:150, :32]))
                        print(
                            json.dumps(
                                dict(
                                    seed=seed,
                                    fault=fault,
                                    k=k,
                                    hp=hp,
                                    scores=scores,
                                    calls=guard.calls,
                                    net=signature(net),
                                )
                            ),
                            file=file,
                            flush=True,
                        )
                print(seed, fault, flush=True)


if __name__ == "__main__" and sys.argv[1] == "dev":
    dev()


def best():
    rows = [json.loads(x) for x in open("dev.jsonl")]
    assert len(rows) == 100
    result = {}
    for k in ("PriorN", "PriorR"):
        grid = {}
        for row in rows:
            if row["k"] != k:
                continue
            assert not any(row["calls"].values())
            a, b, *c = row["scores"]
            grid.setdefault(tuple(row["hp"]), []).append((a + b) / 2 + sum(c))
        assert all(len(v) == 4 for v in grid.values())
        result[k] = list(min(grid, key=lambda h: sum(grid[h])))
    return result


def lock():
    cfg = {k: base[k] for k in ("test", "seeds", "steps", "dev", "world")}
    cfg["best"] = {**base["best"], **best()}
    with open("LOCK.md", "a") as f:
        print("\n唯一入选参数（PriorN 为 η,γ,ε，PriorR 为 λ,β）", best(), file=f)
    cfg["sha"] = {
        str(p): digest(p)
        for p in [
            "LOCK.md",
            "dev.jsonl",
            "soup_env.py",
            "models.py",
            "train_eval.py",
            "raw/dev1.pt",
            "raw/dev2.pt",
            B / "frozen.json",
        ]
        + [B / f"raw/{i}_NoZ.pt" for i in cfg["seeds"]]
    }
    json.dump(cfg, open("frozen.json", "x"), indent=2)


def formal():
    cfg = json.load(open("frozen.json"))
    assert cfg["test"] == base["test"] and cfg["best"] == {**base["best"], **best()}
    for p, h in cfg["sha"].items():
        assert digest(p) == h
    with open("raw/events.jsonl", "x") as f:

        def emit(**row):
            print(json.dumps(row), file=f, flush=True)

        emit(
            lock=digest("frozen.json"),
            gpu=t.cuda.get_device_name(),
            torch=t.__version__,
            tf32=False,
            deterministic=True,
        )
        for name, n, fault in suites():
            S, U, A, hit, E, *_ = sim(cfg["test"][name], n, 64, 200, fault)
            save(
                name,
                dict(s=S.cpu(), a=U.cpu(), adj=A.cpu(), hit=hit.cpu(), energy=E.cpu()),
            )
            assert digest(f"raw/{name}.npz") == digest(B / f"raw/{name}.npz")
            for seed in cfg["seeds"]:
                net = GraphWorldModel(2, False).to(D)
                path = B / f"raw/{seed}_NoZ.pt"
                assert digest(path) == cfg["sha"][str(path)]
                net.load_state_dict(t.load(path, weights_only=True))
                net.eval().requires_grad_(False)
                w = signature(net)
                for k in ["NoZ", "RLS", "BP", "PriorN", "PriorR"] + (
                    ["FrozenN", "FrozenR"] if fault else []
                ):
                    t.manual_seed(seed)
                    with Guard(k) as guard:
                        if k in ["NoZ", "RLS", "BP"]:
                            out = deploy(
                                (S, U, A),
                                k,
                                cfg["best"].get(k),
                                net if k == "NoZ" else None,
                            )
                        else:
                            m = "Prior" + k[-1]
                            out = residual((S, U, A), net, m, cfg["best"][m], k != m)
                    assert signature(net) == w and not any(
                        x.requires_grad for x in net.parameters()
                    )
                    tag = f"{name}_{seed}_{k}"
                    save(tag, out)
                    sha = digest(f"raw/{tag}.npz")
                    if k in ["NoZ", "RLS", "BP"]:
                        assert sha == digest(B / f"raw/{tag}.npz"), tag
                    emit(
                        case=name,
                        seed=seed,
                        kind=k,
                        weights=w,
                        calls=guard.calls,
                        sha=sha,
                        finite=True,
                    )
            print(name, flush=True)
        emit(peak=t.cuda.max_memory_reserved())


if __name__ == "__main__" and sys.argv[1] == "formal":
    formal()

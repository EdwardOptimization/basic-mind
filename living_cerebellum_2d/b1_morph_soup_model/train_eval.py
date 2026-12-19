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


def dev():
    scores = {}
    for seed in (1, 2):
        data = [sim(seed, n, 192, 64, "train")[:3] for n in (2, 3, 4)]
        test = sim(seed, 3, 64, 100)[:3]
        y = test[0][1:].cpu().numpy()
        label = (reflex(test[0][1:]) >= 0.5).cpu().numpy()
        for kind, grid in [
            ("RLS", [[l, b] for l in (0.97, 0.995, 1.0) for b in (0.1, 1.0)]),
            ("BP", [0.003, 0.01, 0.03]),
            ("Fast", [0.001, 0.003]),
        ]:
            for hp in grid:
                t.manual_seed(seed)
                net = train(seed, data, hp, 96, kind)[0] if kind == "Fast" else None
                out = deploy(test, kind, hp, net)
                score = float(
                    ((out["p"] - y) ** 2).mean()
                    + 0.1 * ((out["r"] - label) ** 2).mean()
                )
                print(seed, kind, hp, score, flush=True)
                scores.setdefault(kind, {}).setdefault(json.dumps(hp), []).append(score)
    best = {k: json.loads(min(g, key=lambda x: sum(g[x]))) for k, g in scores.items()}
    json.dump(dict(scores=scores, best=best), open("dev.json", "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] == "dev":
    dev()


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


def formal():
    cfg = json.load(open("frozen.json"))
    for file, h in cfg["sha"].items():
        assert digest(file) == h
    hp = cfg["best"]
    with open("raw/events.jsonl", "x") as log:

        def emit(**d):
            print(json.dumps(d), file=log, flush=True)

        emit(
            lock=digest("frozen.json"),
            gpu=t.cuda.get_device_name(),
            torch=t.__version__,
            tf32=[t.backends.cuda.matmul.allow_tf32, t.backends.cudnn.allow_tf32],
        )
        for seed in cfg["seeds"]:
            data = []
            for n in (2, 3, 4):
                key = seed * 100 + n
                S, U, A, *_ = sim(key, n, 384, 128, "train")
                assert t.equal(A, matrices(list(range(-1, n - 1)))[0])
                data.append((S, U, A))
                emit(
                    train=seed,
                    key=key,
                    n=n,
                    adj=A.tolist(),
                    shape=list(U.shape),
                    perturbed=192,
                )
            for kind in ["Fast", "NoZ", "Hop1"]:
                model, loss = train(seed, data, hp["Fast"], cfg["steps"], kind)
                t.save(model.state_dict(), f"raw/{seed}_{kind}.pt")
                emit(fit=seed, model=kind, weights=signature(model), loss=loss)
                print("fit", seed, kind, np.mean(loss[-30:]), flush=True)
        for name, n, f in suites():
            key = cfg["test"][name]
            S, U, A, hit, E, y, lift = sim(key, n, 64, 200, f)
            assert y >= -1e-6 and S.abs().max() < 100
            save(
                name,
                dict(s=S.cpu(), a=U.cpu(), adj=A.cpu(), hit=hit.cpu(), energy=E.cpu()),
            )
            emit(test=name, key=key, n=n, fault=f, y=y, lift=lift)
            for seed in cfg["seeds"]:
                for kind in ["Fast", "NoZ", "Hop1", "RLS", "BP"] + (
                    ["Frozen"] if f else []
                ):
                    net = None
                    if kind not in ["BP", "RLS"]:
                        net = GraphWorldModel(
                            1 if kind == "Hop1" else 2, kind != "NoZ"
                        ).to(D)
                        src = "Fast" if kind == "Frozen" else kind
                        net.load_state_dict(
                            t.load(f"raw/{seed}_{src}.pt", weights_only=True)
                        )
                        net.eval().requires_grad_(False)
                        assert all(not p.requires_grad for p in net.parameters())
                        w = signature(net)
                    t.manual_seed(seed)
                    with Guard(kind) as guard:
                        out = deploy((S, U, A), kind, hp.get(kind), net)
                    if net:
                        assert signature(net) == w
                    if kind == "Fast":
                        fast = out
                    if kind == "Frozen":
                        for k in out:
                            stop = {"p": 100, "r": 100, "o": 10, "z": 101}[k]
                            assert out[k][:stop].tobytes() == fast[k][:stop].tobytes()
                        assert (out["z"][100:] == out["z"][100]).all()
                    save(f"{name}_{seed}_{kind}", out)
                    emit(
                        case=name,
                        seed=seed,
                        kind=kind,
                        weights=w if net else "",
                        calls=guard.calls,
                        finite=True,
                    )
            print("done", name, flush=True)
        emit(peak=t.cuda.max_memory_reserved())


if __name__ == "__main__" and sys.argv[1] == "formal":
    formal()

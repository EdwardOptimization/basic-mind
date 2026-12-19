from controllers_3d import *
import hashlib, sys, time


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def train(seed, dev):
    t.manual_seed(seed)
    data = [
        batch([(name, seed, 1, i) for i in range(4 if dev else 48)]) for name in tiny
    ]
    for sym, label in [(True, "SymNorm3D"), (False, "DirSum3D")]:
        net = Net(sym).to(D)
        opt = t.optim.AdamW(net.parameters(), lr=0.003)
        iters = 30 if dev else 1800
        lr = t.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.0002)
        gen = t.Generator(device=D).manual_seed(seed)
        losses = []
        for i in range(iters):
            S, R, U, A, _ = data[i % 3]
            b = t.randint(len(S), (512,), device=D, generator=gen)
            j = t.randint(200, (512,), device=D, generator=gen)
            s, z = S[b, j], S[b, j + 1]
            p, l = net(s, U[b, j], A[b], R[b, j])
            loss = (p - z).square().mean() + 0.07 * F.binary_cross_entropy_with_logits(
                l, red(z)
            )
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            lr.step()
            losses.append(loss.detach())
        finite(*net.parameters(), t.stack(losses))
        print(seed, label, float(t.stack(losses)[-20:].mean()), flush=True)
        t.save(net.state_dict(), f"raw/{seed}_{label}.pt")
    assert t.cuda.max_memory_reserved() < 2e9
    Path(f"raw/{seed}_train.json").write_text(
        json.dumps(
            dict(
                peak=t.cuda.max_memory_reserved(),
                hashes={
                    k: sha(f"raw/{seed}_{k}.pt") for k in ["SymNorm3D", "DirSum3D"]
                },
            )
        )
    )


def read(seed, label):
    net = Net(label == "SymNorm3D").to(D)
    net.load_state_dict(
        t.load(f"raw/{seed}_{label}.pt", weights_only=True, map_location=D)
    )
    return net.requires_grad_(False).eval()


@t.no_grad()
def opened(name, seed, nets, dev):
    S, R, U, A, depth = batch([(name, seed, 2, i) for i in range(4 if dev else 32)])
    B, H, N = U.shape
    out = dict(S=S, R=R, U=U, A=A, depth=depth)
    for k, net in enumerate(nets):
        for rev in range(2 if name in ["Snake6", "Quad8"] or dev else 1):
            g = (A.mT if rev else A).contiguous()[:, None]
            p, l = net(S[:, :-1], U, g, R[:, :-1])
            v, Q = S[:, :-1:10], R[:, :-1:10]
            for j in range(10):
                z, h = net(v, U[:, j::10], g, Q)
                Q = advance(Q, v, z)
                v = z.clamp(-6, 6)
                finite(z, h, Q)
            out["p%d%d" % (k, rev)] = cat(p, l.sigmoid()[..., None])
            out["v%d%d" % (k, rev)] = v
    r = RLS(S[:, 0], hp)
    one = []
    ten = []
    for i in range(H):
        if i % 10 == 0:
            v = S[:, i : i + 1]
            for j in range(i, i + 10):
                v, _ = r.pred(v, U[:, j : j + 1], A[:, None])
                v = v.clamp(-6, 6)
            ten.append(v)
        p, l = r.pred(S[:, i : i + 1], U[:, i : i + 1], A[:, None])
        one.append(cat(p, l[..., None]))
        r.update(S[:, i], U[:, i], A, S[:, i + 1])
    out.update(p20=t.cat(one, 1), v20=t.cat(ten, 1))
    finite(*out.values(), r.P, r.W)
    np.savez(f"raw/{seed}_{name}_open", **{k: x.cpu().numpy() for k, x in out.items()})


@t.no_grad()
def deploy(seed, dev):
    guard()
    nets = [read(seed, k) for k in ["SymNorm3D", "DirSum3D"]]
    before = bytesof([p for net in nets for p in net.parameters()])
    for name in ["Biped4"] if dev else zoo:
        opened(name, seed, nets, dev)
    for name in ["Biped4"] if dev else ["Snake6", "Quad8", "Hex12"]:
        for flip in range(1 if name == "Hex12" else 2):
            print(seed, name, flip, time.time(), flush=True)
            closed(name, seed, nets[0], flip, f"raw/{seed}_{name}_{flip}")
    assert before == bytesof([p for net in nets for p in net.parameters()])
    peak = t.cuda.max_memory_reserved()
    assert peak < 3e9
    Path(f"raw/{seed}_audit.json").write_text(
        json.dumps(
            dict(
                peak=peak,
                backward=0,
                grad=0,
                nonfinite=0,
                guard=t.autograd.grad.__name__,
                weights=hashlib.sha256(before).hexdigest(),
                gpu=t.cuda.get_device_name(),
                torch=t.__version__,
            )
        )
    )


if __name__ == "__main__":
    seed = int(sys.argv[2])
    dev = seed in [1, 2]
    if not dev:
        assert seed in range(31, 36)
        for k, v in json.loads(Path("frozen.json").read_text()).items():
            assert sha(k) == v
    (train if sys.argv[1] == "train" else deploy)(seed, dev)

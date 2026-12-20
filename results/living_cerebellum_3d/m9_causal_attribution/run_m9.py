from controllers_m9 import *
from soup_3d_m9 import *
import time, sys


def fail(*args, **kwargs):
    raise RuntimeError("backward")


t.Tensor.backward = t.autograd.backward = t.autograd.grad = fail


def keys(seeds, K):
    return [(n, i, int(i > 2), k) for i in seeds for n in test for k in range(K)]


def targets(b, task, idx=0):
    j = np.arange(8)[None, :]
    a = np.arange(805)[:, None, None] * np.pi / 100
    if task == 1:
        r = (
            0.32 * np.sin(3 * a + j * 1.3)
            + 0.15 * np.sin(5 * a - 0.7 * j)
            + 0.085 * np.sin(8 * a + j)
        )
    else:
        h = np.asarray(idx).reshape(-1, 1)
        pos = b.p
        r = 0.46 * np.sin(
            (3 + h % 2) * a + pos * (1.4 - 2.8 * (h // 2))
        ) + 0.09 * np.sin(6 * a + 0.6 * pos)
    return (r * b.mask).astype("f")


def probe(ks, folder):
    b = Batch(ks * 4)
    r = targets(b, 2, np.repeat(np.arange(4), len(ks)))
    s, l = b.step()
    assert not l[:, 0].any()
    logs = [l]
    for i in range(200):
        u = (1.85 * (r[i] - s[..., 0]) - 0.64 * s[..., 1] + 0.36 * r[i]).clip(-0.5, 0.5)
        s, l = b.step(u)
        logs.append(l)
    l = np.array(logs)
    score = l[-1, :, 2] - l[0, :, 2] - 0.3 * (l[:, :, 4] <= 0).mean(0)
    idx = score.reshape(4, -1).argmax(0)
    np.savez(folder + "/probe.npz", idx=idx, logs=l)
    return idx


@t.no_grad()
def run(seeds, a, group, configs, ks, task, folder, idx=None, steps=800, garbage=False):
    start = time.time()
    combos = [(c, k) for k in configs for c in group]
    m = len(combos)
    base = Batch(ks)
    refs = targets(base, task, idx)
    b = Batch([k for k in ks for _ in combos])
    arms, grid = zip(*(combos * len(ks)))
    net = network(seeds, a) if min(group) >= 4 else None
    c = Controller(
        seeds,
        a,
        arms,
        [(neural if net else classic)[k] for arm, k in zip(arms, grid)],
        b,
        net,
    )
    rng = np.random.default_rng([9, a, task, seeds[0]])
    bias = rng.uniform(-0.08, 0.08, base.mask.shape)
    s, l = b.step(a=a)
    old = np.zeros_like(b.mask)
    assert not l[:, 0].any()
    S = []
    L = [l]
    U = []
    G = []
    fault = b.f[b.row, b.p]
    for i in range(steps):
        if garbage:
            s[..., 12] = np.random.default_rng(i).normal(size=old.shape)
        state = rng.bit_generator.state
        x = sense(s[::m], a, rng, bias, old[::m])
        # broadcast identical measurement errors over arms
        err = x.astype("d") - s[::m, :, : x.shape[-1]]
        if a == 2:
            err[..., 12] = x[..., 12] - old[::m]
        x = s[..., : x.shape[-1]].copy()
        if a == 2:
            x[..., 12] = old
            old = s[..., 12]
        x += err.repeat(m, 0)
        z = rng.normal(size=(len(ks), 3, 8)).astype("f")
        noise = np.concatenate([z * 0, z, -z], 1)[:, 2:]
        ref = refs[i : i + 5].transpose(1, 0, 2)
        u = c.act(i, T(x), T(ref.repeat(m, 0)), T(noise.repeat(m, 0))).cpu().numpy()
        S.append(s[..., [0, 11]])
        U.append(u)
        G.append(c.g.cpu().numpy())
        applied = c.u.cpu().numpy() * (fault if i // 200 % 2 else 1)
        s, l = b.step(applied, a)
        L.append(l)
    data = dict(
        S=np.stack(S),
        U=np.stack(U),
        G=np.stack(G),
        L=np.stack(L),
        fault=fault,
        p=b.p,
        ref=refs,
        combos=combos,
    )
    assert all(np.isfinite(v).all() for v in data.values())
    if folder:
        np.savez(f"{folder}/T{task}A{a}C{group[0]}.npz", **data)
    print(
        task,
        a,
        group,
        steps,
        round(time.time() - start, 2),
        np.max(data["L"][..., 0]),
        np.sum(data["L"][..., 1]),
        flush=True,
    )
    return data


def dev():
    seeds = [1, 2]
    ks = keys(seeds, 1)
    scores = {}
    for a in [3, 1, 2]:
        for g in [[1, 2, 3], [4, 5, 6]]:
            d = run(seeds, a, g, range(4), ks, 1, "dev")
            mask = (d["p"] > 0) & (d["p"] <= np.repeat([5, 6, 7] * 2, 12)[:, None])
            e = ((d["S"][..., 0] - d["ref"][:800].repeat(12, 1)) ** 2 * mask).sum(
                -1
            ) / mask.sum(-1)
            v = (
                (
                    (e[300:400].mean(0) + e[600:650].mean(0)) * 0.5
                    + 0.03 * (d["L"][:, :, 4] <= 0).mean(0)
                )
                .reshape(6, 4, 3)
                .mean(0)
            )
            scores[f"{a}_{g[0]}"] = dict(
                values=v.tolist(), chosen=int(v.mean(1).argmin())
            )
            Path("dev/grid.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__" and "dev" in sys.argv:
    dev()


def formal():
    from freeze import check

    check()
    seeds = list(range(101, 121))
    ks = keys(seeds, 4)
    idx = probe(ks, "raw")
    grid = json.loads(Path("dev/grid.json").read_text())
    for a in (1, 2, 3):
        for task in (1, 2):
            for group in [[1, 2, 3], [4, 5, 6]]:
                k = grid[f"{a}_{group[0]}"]["chosen"]
                run(seeds, a, group, [k], ks, task, "raw", idx)
                Path("results/gpu.json").write_text(
                    json.dumps(
                        dict(
                            peak_reserved=t.cuda.max_memory_reserved(),
                            peak_allocated=t.cuda.max_memory_allocated(),
                        )
                    )
                )


if __name__ == "__main__" and "formal" in sys.argv:
    formal()

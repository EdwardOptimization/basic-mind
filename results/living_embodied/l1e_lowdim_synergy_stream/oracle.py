from common import *
from multiprocessing import Pool

B = dict(np.load("raw/healthy_basis.npz"))


def trial(args):
    w, n = args
    out = []
    for s in (1, 2):
        q = Quad(s)
        x = q.reset()
        vsum = 0
        noise, force = weather(s, n)
        for i in range(n):
            h, y = net(x + noise[i])
            z = np.clip((h - B["mu"]) @ B["proj"], -3, 3)
            u = np.tanh(y + w[:, :3] @ z + w[:, 3] + w[:, 4] * np.tanh(y)).astype("f")
            x, v, _ = q.step(u, (1, 3), force[i], False)
            vsum += v
        out.append(vsum * 1000 / n)
    return out


if __name__ == "__main__":
    r = np.random.default_rng(12)
    m = np.zeros((8, 5))
    log = []
    best = -1e6
    with Pool(10) as p:
        for g in range(40):
            W = m + r.normal(size=(20, 8, 5)) * (0.24 * 0.96**g)
            W[0] = m
            a = np.array(p.map(trial, [(w, 500) for w in W]))
            idx = np.argsort(-a.mean(1))[:5]
            m = W[idx].mean(0)
            b = np.array(p.map(trial, [(w, 1500) for w in W[idx]]))
            j = np.argmax(b.min(1))
            score = b[j].min()
            if score > best:
                best = score
                win = W[idx[j]]
                pair = b[j]
            print(g, b[j], best, flush=True)
            log.append(
                dict(g=g, short=a.tolist(), long=b.tolist(), elite=W[idx].tolist())
            )
            Path("results/subspace_oracle.json").write_text(
                json.dumps(
                    dict(
                        seeds=[1, 2],
                        basis=sha("raw/healthy_basis.npz"),
                        winner=win.tolist(),
                        mm_s=pair.tolist(),
                        history=log,
                    )
                )
            )
            if best >= 150:
                break

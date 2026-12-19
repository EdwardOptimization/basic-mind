from model_root_3d import *
from soup_3d_m6b import *
import time

names = ["Snake6", "Quad8", "Hex12", "Alien5"]


def dataset(seed, name, count, length):
    out = []
    for k in range(count):
        w = Body(name, seed, 0 if seed < 3 else 6, k + 100)
        rng = w.r
        n = w.m.nu
        a = rng.uniform(-0.85, 0.85, (length // 5 + 1, n))
        u = (
            a[np.arange(length) // 5]
            if k % 2
            else np.stack(
                [np.interp(np.arange(length), np.arange(len(a)) * 5, v) for v in a.T], 1
            )
        )
        s, r = w.obs()
        rows = [(s, r, np.zeros(n + 1), np.zeros(5))]
        for x in u:
            dep = w.tick(x)
            rows.append((*w.obs(), np.r_[0, x], dep))
        out.append(list(map(np.stack, zip(*rows))))
    return T(w.A), *[T(np.stack(x)) for x in zip(*out)]


def train(seed, folder):
    start = time.time()
    assert "5080" in t.cuda.get_device_name()
    t.manual_seed(seed)
    net = Net().to(D)
    opt = t.optim.AdamW(net.parameters(), lr=0.002, capturable=True, fused=True)
    sets = [dataset(seed, name, 32, 200) for name in tiny]
    assert max(float(x[-1].max()) for x in sets) < 0.026
    print(
        "data", time.time() - start, max(float(x[-1].max()) for x in sets), flush=True
    )
    for h, steps in [(1, 400), (6, 800)]:
        graphs = []
        for A, S, R, U, _ in sets:

            def step():
                opt.zero_grad(set_to_none=True)
                b = t.randint(len(S), (128,), device=D)
                i = t.randint(S.shape[1] - h, (128,), device=D)
                s, r = S[b, i], R[b, i]
                loss = 0
                for j in range(1, h + 1):
                    z = S[b, i + j]
                    p, l = net(s, U[b, i + j], A, r)
                    r, s = roll(r, s, p)
                    loss = (
                        loss
                        + (p - z).square().mean()
                        + 0.006
                        * F.binary_cross_entropy_with_logits(l[:, 1:], red(z)[:, 1:])
                        + 2 * (s[:, 0, 5:8] - z[:, 0, 5:8]).square().mean()
                        + 0.5 * (s[:, 0, 2:5] - z[:, 0, 2:5]).square().mean()
                    )
                loss = loss / h
                loss.backward()
                t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=False)
                opt.step()
                return loss

            stream = t.cuda.Stream()
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                for _ in range(4):
                    step()
            t.cuda.current_stream().wait_stream(stream)
            graph = t.cuda.CUDAGraph()
            with t.cuda.graph(graph):
                loss = step()
            graphs.append((graph, loss))
        for i in range(steps):
            graphs[i % 3][0].replay()
        print(
            seed,
            h,
            [float(x) for _, x in graphs],
            time.time() - start,
            t.cuda.max_memory_reserved(),
            flush=True,
        )
        del graphs, graph
    file = Path(folder) / f"{seed}_SymNorm3DRoot.pt"
    t.save(net.state_dict(), file, _use_new_zipfile_serialization=False)
    assert file.stat().st_size <= 81920


if __name__ == "__main__":
    seed = int(sys.argv[1])
    train(seed, "dev" if seed < 3 else "raw")

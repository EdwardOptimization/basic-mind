from quad_env import *
import torch

D = torch.load(
    "../l1b_living_quadruped/raw/warm.pt", map_location="cpu", weights_only=False
)
S = D["scale"].numpy()


def net(name):
    return [a.numpy() for a in D[name].values()]


A = net("actor")
P = net("pred")


def f(x, l, act):
    a, b, c, d, e, g = l
    return e @ act(c @ act(a @ x + b) + d) + g


if __name__ == "__main__":
    print(S, D["err"])
    for fun in [lambda x: x.clip(0), np.tanh, lambda x: x / (1 + np.exp(-x))]:
        for s in [1, S, 1 / S]:
            q = Quad(1)
            x = q.reset()
            r = []
            p = []
            for i in range(1500):
                u = np.tanh(f(x * s, A, fun))
                y, v, c = q.step(u, audit=False)
                r.append(v)
                p.append([f(np.r_[x * s, u], P, fun), y, x])
                x = y
            a, b, c = np.array(p).transpose(1, 0, 2)
            print(
                fun,
                s is S,
                np.mean(r),
                x[24],
                [
                    round(float(np.mean(abs(a - t)[:, :16])), 4)
                    for t in (b, b * S, b / S, b - c, (b - c) * S, (b - c) / S)
                ],
            )

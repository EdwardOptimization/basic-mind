import runtime
import gpu_engine as ge, numpy as np, warp as wp, time
from streams import gpu_data


def batch(dna, L, g):
    arm, rep, cand, seed = np.indices((4, 2, 256, 2)).reshape(4, -1)
    j = np.column_stack([arm * 0, rep * 2 + seed, arm, arm * 0 + L]).astype("i")
    d = np.zeros((len(j), 64), "f")
    d[:, :63] = dna[arm, rep, cand]
    d[:, 63] = arm % 2
    j3 = np.tile(j, (3, 1))
    j3[:, 0] = np.arange(3).repeat(len(j))
    j[:, 0] = 3
    a = gpu_data(g)
    return [(np.tile(d, (3, 1)), j3, *a), (d, j, *a)]


def construct(args):
    eng = [ge.Engine("quad", 12288), ge.Engine("crawler", 4096)]
    for e, a in zip(eng, args):
        e.capture(a)
    wp.synchronize()
    return eng


def launch(eng, k, t):
    for _ in range(t):
        for e in eng:
            wp.capture_launch(e.graph[k], stream=e.stream)
    wp.synchronize()


if __name__ == "__main__":
    ge.init()
    args = batch(np.zeros((4, 2, 256, 63), "f"), 240, 1)
    eng = construct(args)
    for e, a in zip(eng, args):
        e.reset(*a)
    wp.synchronize()
    launch(eng, True, 10)
    for e in eng:
        print(e.state.numpy()[0], e.errors.numpy().max(0), e.d.overflow.numpy().max())

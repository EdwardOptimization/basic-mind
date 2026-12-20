from sim import *

T = 9000
seeds = tuple(range(1, 17))
w, g = context(seeds, T)
a = np.empty((len(seeds), T, 79))
lib.probe(len(seeds), T, ptr(w), ptr(g), ptr(a))
err = a[:, :, 3:41]
mag = a[:, :, 41:]
print(a[:, :1500, 0].mean())
for decay in [0, 0.16, 0.6, 1]:
    z = np.fromfile("raw/net.bin", np.float32)[-76:].reshape(2, -1).prod(0)
    score = err / (0.009 + mag + decay * z)
    for r in [score.max(2), np.sort(score, axis=2)[:, :, -2]]:
        for sl in [
            slice(1, 1500),
            slice(1500, 3000),
            slice(3050, 7500),
            slice(7510, 9000),
        ]:
            print(
                decay,
                sl,
                np.percentile(r[:, sl], [0, 5, 50, 95, 99.99, 100]).round(2),
                np.bincount(score[:, sl].argmax(2).ravel()).argsort()[-4:],
            )
        print(
            "peak", np.unravel_index(score[:, 1:3000].argmax(), score[:, 1:3000].shape)
        )

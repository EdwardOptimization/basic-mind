from sim import *
import time

seeds, cfg = schedule(1)
z = np.random.default_rng(345).standard_normal((48, 52))
z[0, :] = 0
t = time.perf_counter()
a = run(decode(z), seeds, training=True, cfg=cfg)
print(
    "seconds",
    time.perf_counter() - t,
    "steps/s",
    192 * 37000 / (time.perf_counter() - t),
)
for k, x in zip(fields, a.T):
    print(k, x[:, 0].round(3), np.percentile(x, [0, 25, 50, 75, 100]).round(3))
print(
    "feasible",
    ((a[:, :, [1, 3, 10]].sum((1, 2)) == 0) & (a[:, :, 4].max(1) <= 200)).sum(),
)

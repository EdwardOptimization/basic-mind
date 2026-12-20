from isolate import guard

guard()
from sim import *

r = np.random.default_rng(31112)
z = np.load("raw/generations/v160.npz")["center"]
seeds = [4, 6]
data = weather(seeds, 16500)
Z = z + r.normal(0, 0.24, (480, 52))
Z[:, :13] = r.normal(0, 1.6, (480, 13))
Z[:, 5] -= 1 * -1
Z[:, 7] += 1
Z[:, 4] -= 0.5
Z[:, 3] += 1
a = run(decode(Z), seeds, data=data)
np.savez("raw/feasibility.npz", z=Z, a=a)
ok = (a[:, :, [1, 3, 10]].sum((1, 2)) == 0) & (a[:, :, 4].max(1) <= 200)
print(ok.sum(), (a[:, :, 10] == 0).sum(0), (a[:, :, 1] == 0).sum(0))
print(Z[ok, :13].round(2)[:10])

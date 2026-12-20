from screen import *

d = []
for i in range(8):
    x = np.load(f"raw/refine{i}.npz")
    a = x["metrics"]
    j = x["k"][np.isfinite(scores(a))]
    d.extend(x["Z"][j])
a = run(decode(np.array(d)), range(1, 17))
np.savez("raw/initial.npz", z=d, metrics=a)
print(scores(a))
print("awake,storm,late return,fall")
for k in [1, 3, 4, 10]:
    print((a[:, :, k] > (200 if k == 4 else 0)).sum(1))
print(a[:, :, 6].mean(1))

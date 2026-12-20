from screen import *

r = np.random.default_rng(93832)
center = np.load("raw/generations/v160.npz")["center"]
four = weather([4], 16500)
six = weather([6], 16500)
both = weather([4, 6], 16500)
for it in range(8):
    Z = center + r.normal(0, 0.18, (640, 52))
    Z[:, :17] = r.normal(
        [0.35, 1, 3, 3, -0.8, 2, 0, 3, 0.4, 0, 1.5, 2, 1, 2, 0.5, 0.7, 0.7],
        [0.6, 0.6, 1, 0.9, 0.6, 0.6, 0.5, 1.2, 1, 1, 1, 1, 1, 1, 0.8, 0.8, 0.8],
        (len(Z), 17),
    )
    d = decode(Z)
    a = prefix(d, 4, 3300, four)
    j = np.where(safe(a))[0]
    b = prefix(d[j], 6, 3000, six)
    k = j[safe(b)]
    metrics = run(d[k], [4, 6], data=both) if len(k) else np.empty((0, 2, 20))
    print(it, len(j), len(k), np.isfinite(scores(metrics)).sum(), flush=True)
    np.savez(f"raw/refine{it}.npz", Z=Z, b=b, a=a, j=j, k=k, metrics=metrics)
    if np.isfinite(scores(metrics)).sum() >= 4:
        break

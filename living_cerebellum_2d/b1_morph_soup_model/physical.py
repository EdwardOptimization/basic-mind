from soup_env import *
import json

out = []
for seed in [1, 2]:
    for n in [2, 3, 4, 5, 7, 6, 8, 10]:
        for mode in ["quiet", "normal"] + (faults if n in (3, 6) else []):
            S, u, A, hit, E, y, lift = sim(
                seed, n, 64, fault=mode, quiet=mode == "quiet"
            )
            d = dict(
                seed=seed,
                n=n,
                mode=mode,
                min_y=y,
                lift=lift,
                max=float(S.abs().max()),
                rate=float((reflex(S[:-1]) >= 0.5).float().mean()),
                E0=float(E[0].mean()),
                tail=float(E[-40:].mean()),
            )
            if mode == "normal":
                base = S
            if mode in faults:
                assert t.equal(base[:101], S[:101])
                d["response"] = float((S[101:] - base[101:]).square().mean().sqrt())
            if mode == "JointLock":
                for name, x in [("healthy", base), ("locked", S)]:
                    d[name] = float(x[101:, :, :, 7][:, hit.bool()].abs().mean() * 3)
                d["motion"] = float(
                    (S[101:, :, :, 0] - S[100, :, :, 0])[:, hit.bool()].abs().max()
                )
            print(d, flush=True)
            out.append(d)
json.dump(out, open("physics.json", "w"), indent=1)

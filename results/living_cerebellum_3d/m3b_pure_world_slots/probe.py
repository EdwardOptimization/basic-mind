from run_m3b import *


@t.no_grad()
def probe():
    net = init(1)
    for name in NAMES:
        out = []
        for seed in (1, 2):
            d = np.load(f"dev/{seed}_{name}.npz")
            for k in range(4):
                b = World(name, seed, k, "A")
                variants = [copy.deepcopy(b) for _ in range(3)]
                for r, v in enumerate(variants):
                    v.switch(r)
                for i, u in enumerate(d["motor"][:180, 12 + k]):
                    if i >= 30:
                        s, R = b.obs()
                        p = (
                            net(mask(T(s)[None]), T(u)[None], T(b.A)[None], T(R)[None])[
                                0
                            ][0]
                            .cpu()
                            .numpy()
                        )
                        z = []
                        for v in variants:
                            v.d = copy.deepcopy(b.d)
                            mj.mj_forward(v.m, v.d)
                            z.append(v.step(u)[0])
                        out.append((np.stack(z) - p)[..., :11])
                    b.step(u)
        e = np.array(out)
        print(name, "R0 R1 R2 paired_delta1 paired_delta2")
        for g in [slice(0, 11), slice(1, 2), slice(5, 8), slice(8, 11)]:
            x = e[..., g]
            print(
                np.sqrt(
                    np.mean(np.concatenate([x, x[:, 1:] - x[:, :1]], 1) ** 2, (0, 2, 3))
                )
            )


probe()

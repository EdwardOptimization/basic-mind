from model_m9 import *
from soup_3d_m9 import *
import time


def train(seed, a):
    r = np.random.default_rng([seed, a, 99])
    t.manual_seed(seed * 100 + a)
    b = Batch([(n, seed, 0, k) for n in tiny for k in range(6)])
    bias = r.uniform(-0.08, 0.08, b.mask.shape)
    s, l = b.step(a=a)
    old = np.zeros_like(b.mask)
    X = []
    U = []
    L = [l]
    v = old
    for i in range(301):
        X.append(sense(s, a, r, bias, old))
        if a == 2:
            old = s[..., 12]
        if i % 6 == 0:
            v = r.uniform(-0.44, 0.44, b.mask.shape)
        # Transition labelled by applied action, delayed queue rolled explicitly at deployment
        u = (v + r.normal(0, 0.075, v.shape)).clip(-0.55, 0.55).astype("f") * b.mask
        U.append(u if a != 3 or i else u * 0)
        s, l = b.step(U[-1], a)
        L.append(l)
    L = np.stack(L)
    assert L[..., 0].max() < 0.026
    x = T(np.stack(X))
    u = T(np.stack(U))
    A = T(b.A)
    mask = T(b.mask)
    mask[:, 0] = 1
    net = Net(x.size(-1)).cuda()
    opt = t.optim.AdamW(net.parameters(), lr=0.003, foreach=True)
    for j in range(650):
        i, k = (
            t.randint(300, (128,), device="cuda"),
            t.randint(b.B, (128,), device="cuda"),
        )
        p, h = net(x[i, k], u[i, k], A[k])
        z = x[i + 1, k]
        err = (p - z).square()
        loss = (
            (
                err.mean(-1)
                + err[..., 1]
                + 0.2 * err[..., 0]
                + 0.02
                * F.binary_cross_entropy_with_logits(
                    h, (red(z) > 1).float(), reduction="none"
                )
            )
            * mask[k]
        ).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if j == 520:
            opt.param_groups[0]["lr"] = 0.0007
    assert np.isfinite(loss.item())
    f = Path("dev" if seed < 3 else "raw") / f"{seed}_A{a}.pt"
    t.save(net.cpu().state_dict(), f, _use_new_zipfile_serialization=False)
    print(seed, a, f.stat().st_size, loss.item(), flush=True)
    assert f.stat().st_size <= 81920
    f.with_suffix(".json").write_text(
        json.dumps(
            dict(
                depth=L[..., 0].max(),
                contacts=L[..., 1].sum(),
                initial=L[0, :, 0].max(),
                loss=loss.item(),
                peak=t.cuda.max_memory_reserved(),
            )
        )
    )


if __name__ == "__main__":
    import sys

    formal = "formal" in sys.argv
    if formal:
        from freeze import check

        check()
    for seed in range(101, 121) if formal else [1, 2]:
        for a in (1, 2, 3):
            train(seed, a)

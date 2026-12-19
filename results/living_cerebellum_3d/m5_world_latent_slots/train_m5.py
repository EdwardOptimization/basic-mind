from world_model_3d import *
from soup_3d_m5 import tiny


def train(seed):
    t.manual_seed(seed)
    net = WorldNet().cuda()
    print("params", sum(x.numel() for x in net.parameters()), flush=True)
    data = []
    for name in tiny:
        f = np.load(path(seed).parent / f"{seed}_{name}.npz")
        assert f["arr_4"].max() < 0.026
        data.append([T(f[f"arr_{j}"]) for j in range(4)])
    opt = t.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, 3600, eta_min=0.0002)
    for i in range(3600):
        s, r, a, A = data[i % 3]
        k = t.randint(len(s), (256,), device=D)
        j = t.randint(24, 198, k.shape, device=D)
        c = (t.rand(len(k), 1, device=D) * (j[:, None] - 19)).long() + t.arange(
            20, device=D
        )
        ix = k[:, None]
        z = net.encode(s[ix, c], a[ix, c], s[ix, c + 1]) * (
            t.rand(len(k), 1, device=D) > 0.1
        )
        x, R = s[k, j], r[k, j]
        loss = 0
        for l in range(3):
            p, _ = net(x, a[k, j + l], A[k], R, z)
            e = (p - s[k, j + l + 1]).square()
            loss = loss + (e[..., :11].mean() + 0.02 * e[..., 11].mean()) / (l + 1) ** 2
            if l < 2:
                R = advance(R, x, p)
            x = p
        opt.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i % 900 == 899:
            print(seed, i, loss.item(), flush=True)
    t.save(net.cpu().state_dict(), path(seed))
    print(path(seed).stat().st_size, flush=True)
    assert path(seed).stat().st_size <= 81920


if __name__ == "__main__":
    for seed in [1, 2]:
        train(seed)

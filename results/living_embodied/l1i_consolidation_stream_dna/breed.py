from lab import *
import csv, time, json

masks = [10] * 10 + [2, 8, 32, 128, 130, 40]


def score(x):
    v = x[:, :, 6]
    u = v.sort(1).values
    tail = (u[:, :5].sum(1) + 0.6 * u[:, 5]) / 5.6
    med = u[:, 7:9].mean(1)
    wash = (x[:, :, 7] - v).relu().mean(1)
    penalty = (
        400 * (x[:, :, 1:4].sum(2) > 0).float().mean(1)
        + 200 * x[:, :, 9].mean(1)
        + 120 * ((x[:, :, 8] > 200) & (x[:, :, 9] == 0)).float().mean(1)
        + (450 - x[:, :, 0].mean(1)).relu()
    )
    front_v = v[:, :10]
    f = front_v.sort(1).values
    cvar = (f[:, :3].sum(1) + 0.5 * f[:, 3]) / 3.5
    obj = tail + med + v.mean(1) - wash
    focal = (
        cvar + f[:, 4:6].mean(1) + f.mean(1) - (x[:, :10, 7] - front_v).relu().mean(1)
    )
    return 0.3 * obj + 0.7 * focal - penalty


def breed(tag, gens=10, size=10):
    assert not Path("LOCK.md").exists()
    device = "cuda"
    assert "5080" in torch.cuda.get_device_name()
    tr, va = map(popdata, (train, valid))
    st = time.time()
    centers = torch.tensor(np.stack([initial] * 2), device=device)
    sd = torch.tensor(scale, device=device)
    rng = [
        torch.Generator(device=device).manual_seed(72000 + 100 * tag + a)
        for a in range(2)
    ]
    pool = [centers[a : a + 1] for a in range(2)]
    with open(f"results/dev_evo{tag}.csv", "x") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "run",
                "gen",
                "arm",
                "fitness",
                "train_mean",
                "train_median",
                "valid_mean",
                "valid_median",
                "valid_low10",
                "seconds",
            ]
        )
        for gen in range(gens + 1):
            n = 1 if gen == 0 else size
            candidates = []
            for a in range(2):
                if gen == 0:
                    p = pool[a]
                else:
                    idx = torch.randint(
                        len(pool[a]), (size,), generator=rng[a], device=device
                    )
                    p = pool[a][idx] + sd * torch.randn(
                        size, 44, generator=rng[a], device=device
                    ) * (1 - 0.65 * (gen - 1) / gens)
                    p[0] = pool[a][0]
                candidates.append(p)
            g = torch.cat(candidates).cpu().numpy()
            jobs = [
                (a * n + i, j, m, a)
                for a in range(2)
                for i in range(n)
                for j, m in enumerate(masks)
            ]
            x = run(g, tr, jobs)[0].reshape(2 * n, 16, -1)
            sc = score(torch.tensor(x, device=device)).reshape(2, n)
            order = sc.argsort(descending=True)
            for a in range(2):
                pool[a] = candidates[a][order[a, :3]]
            ix = order[:, 0].cpu().numpy() + n * np.arange(2)
            val = run(
                g[ix], va, [(a, j, front, a) for a in range(2) for j in range(8)]
            )[0].reshape(2, 8, -1)
            np.savez(
                f"raw/run{tag}_gen{gen}.npz",
                dna=g,
                train=x,
                score=sc.cpu().numpy(),
                idx=ix,
                valid=val,
            )
            for a, name in enumerate(["consol", "noconsol"]):
                y = x[ix[a], :, 6]
                z = val[a, :, 6]
                row = [
                    tag,
                    gen,
                    name,
                    sc[a, ix[a] % n].item(),
                    y.mean(),
                    np.median(y),
                    z.mean(),
                    np.median(z),
                    sum(z < 10),
                    time.time() - st,
                ]
                w.writerow(row)
                print(
                    *[round(q, 2) if isinstance(q, float) else q for q in row],
                    flush=True,
                )
                if gen == gens:
                    np.savez(f"raw/{name}_dna.npz", dna=g[ix[a]])
            f.flush()
    Path(f"raw/access{tag}.json").write_text(json.dumps(sorted(seen)))


if __name__ == "__main__":
    breed(*map(int, sys.argv[1:]))

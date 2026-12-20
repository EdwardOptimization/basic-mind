from evolve import *


def extend():
    torch.cuda.manual_seed(813811)
    initial = np.load("raw/initial.npz")
    j = finalists(initial["metrics"])
    assert j is not None
    center.copy_(torch.tensor(initial["z"][j], device=device))
    sd[:17] = 0.018
    sd[17:] = 0.09
    archive = list(decode(initial["z"]))
    path = Path("raw/extra")
    path.mkdir(exist_ok=True)
    valid = range(17, 25)
    track = weather(valid, 16500)
    start = time.monotonic()
    others = [i for i in range(1, 17) if i != 4]
    with open("results/continuation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "generation lives feasible best robust_median sigma_min sigma_mean sigma_max validation_pure validation_median validation_late validation_falls training_seconds elapsed".split()
        )
        for g in range(65):
            dt = 0
            best = med = ""
            n = 0
            if g:
                seeds = [4, others[(g - 1) % 15]]
                eps = propose()
                dna = decode((center + sd * eps).cpu().numpy())
                t = time.monotonic()
                a = run(dna, seeds)
                dt = time.monotonic() - t
                ranks = scores(a)
                n = np.isfinite(ranks).sum()
                if n:
                    archive.append(dna[ranks.argmax()])
                    best = ranks.max()
                    med = np.median(ranks[np.isfinite(ranks)])
                    ix = torch.as_tensor(ranks, device=device).argsort(descending=True)[
                        : min(8, n)
                    ]
                    weights = torch.log(
                        (len(ix) + 0.5) / torch.arange(1, len(ix) + 1, device=device)
                    )
                    weights /= weights.sum()
                    z = eps[ix]
                    v = weights @ z
                    velocity.copy_(
                        clip(
                            0.77 * velocity + 0.36 * v / v.norm().clamp_min(1e-8), 0.65
                        )
                    )
                    center.add_(sd * velocity)
                    sd.mul_(
                        (0.05 * (weights @ (z * z - 1)).clamp(-1, 1) - 0.004).exp()
                    ).clamp_(0.002, 0.2)
                np.savez(
                    path / f"{g:03}.npz",
                    seeds=seeds,
                    dna=dna,
                    metrics=a,
                    epsilon=eps.cpu().numpy(),
                    velocity=velocity.cpu().numpy(),
                )
            d = decode(center.cpu().numpy())
            if g and g % 4 == 0:
                archive.append(d)
            v = run(d, valid, data=track)[0]
            np.savez(
                path / f"v{g:03}.npz",
                center=center.cpu().numpy(),
                sd=sd.cpu().numpy(),
                dna=d,
                metrics=v,
            )
            w.writerow(
                [
                    GEN + g,
                    GEN * 192 + g * 96,
                    n,
                    best,
                    med,
                    *[float(x) for x in (sd.min(), sd.mean(), sd.max())],
                    v[:, 6].mean(),
                    np.median(v[:, 6]),
                    v[:, 8].mean(),
                    v[:, 10].sum(),
                    dt,
                    time.monotonic() - start,
                ]
            )
            f.flush()
            if g % 8 == 0:
                print(
                    "extra", g, "seconds", round(time.monotonic() - start), flush=True
                )
    candidates = np.stack(archive)
    full = range(1, 17)
    data = weather(full, 16500)
    metrics = np.concatenate(
        [
            run(candidates[i : i + 8], full, data=data)
            for i in range(0, len(candidates), 8)
        ]
    )
    index = finalists(metrics)
    assert index is not None
    np.savez("raw/second.npz", dna=candidates, metrics=metrics, chosen=index)
    d = candidates[index]
    np.savez("raw/evo_dna.npz", dna=d)
    print(
        "selected",
        index,
        hashlib.sha256(Path("raw/evo_dna.npz").read_bytes()).hexdigest(),
        flush=True,
    )
    np.save("raw/validation_final.npy", run(d, valid, data=track)[0])
    print("elapsed", time.monotonic() - start)


if __name__ == "__main__":
    extend()

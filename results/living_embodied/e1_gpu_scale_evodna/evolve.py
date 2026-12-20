from isolate import guard

guard()
import os, time, csv, hashlib, sys
from pathlib import Path
from sim import *
from policy import *
import torch

torch.set_grad_enabled(False)
assert torch.cuda.is_available() and "5080" in torch.cuda.get_device_name()
print(
    torch.cuda.get_device_name(),
    torch.cuda.get_device_capability(),
    torch.version.cuda,
    torch.__version__,
)
torch.cuda.manual_seed(683501)
device = "cuda"
center = torch.zeros(52, device=device)
velocity = center.clone()
sd = torch.full_like(center, 0.36)


def clip(v, r):
    return v * (r / torch.linalg.vector_norm(v).clamp_min(r))


def propose():
    x = torch.randn(POP // 2, 52, device=device)
    return torch.cat([x, -x])


def select(eps, a):
    # Mirrored PGPE, truncation utility, per-coordinate log scales, ClipUp.
    reward = torch.as_tensor(scores(a), device=device)
    idx = reward.argsort(descending=True)
    n = min(12, int(torch.isfinite(reward).sum()))
    if n == 0:
        return 0
    weights = torch.log((n + 0.5) / torch.arange(1, n + 1, device=device))
    weights /= weights.sum()
    z = eps[idx[:n]]
    step = weights @ z
    velocity.copy_(
        clip(0.82 * velocity + 0.073 * step / step.norm().clamp_min(1e-8), 0.16)
    )
    center.add_(velocity).clamp_(-3, 3)
    sd.mul_((0.065 * (weights @ (z * z - 1)).clamp(-1, 1) - 0.002).exp()).clamp_(
        0.06, 0.60
    )
    return n


def main():
    root = Path("raw/generations")
    root.mkdir(exist_ok=True)
    valid = tuple(range(17, 25))
    track = weather(valid, 16500)
    ctx = {k: weather(schedule(k)[0], 9250) for k in range(1, 5)}

    def assess(g, d):
        a = run(d, valid, data=track)[0]
        return a

    archive = []
    start = time.monotonic()
    with open("results/evolution.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "generation lives feasible best robust_median sigma_min sigma_mean sigma_max validation_pure validation_median validation_late validation_falls training_seconds elapsed".split()
        )
        for gen in range(GEN + 1):
            dt = 0
            best = median = ""
            n = 0
            if gen:
                seeds, cfg = schedule(gen)
                eps = propose()
                dna = decode((center + sd * eps).cpu().numpy())
                t = time.monotonic()
                a = run(dna, seeds, training=True, data=ctx[(gen - 1) % 4 + 1], cfg=cfg)
                dt = time.monotonic() - t
                ranks = scores(a)
                n = np.isfinite(ranks).sum()
                select(eps, a)
                if n:
                    best = ranks.max()
                    median = np.median(ranks[np.isfinite(ranks)])
                    archive.append(dna[ranks.argmax()])
                np.savez(
                    root / f"{gen:03}.npz",
                    seeds=seeds,
                    cfg=cfg,
                    dna=dna,
                    metrics=a,
                    epsilon=eps.cpu().numpy(),
                    velocity=velocity.cpu().numpy(),
                )
            d = decode(center.cpu().numpy())
            if gen % 4 == 0:
                archive.append(d)
            v = assess(gen, d)
            np.savez(
                root / f"v{gen:03}.npz",
                center=center.cpu().numpy(),
                sd=sd.cpu().numpy(),
                dna=d,
                metrics=v,
            )
            writer.writerow(
                [
                    gen,
                    gen * POP * 4,
                    n,
                    best,
                    median,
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
            if gen % 10 == 0:
                print(
                    "gen", gen, "seconds", round(time.monotonic() - start), flush=True
                )
    # Training-only tournament, same 16 training seeds and full horizon for every finalist.
    full = range(1, 17)
    arena = weather(full, 16500)
    candidates = np.stack(archive)
    results = []
    for i in range(0, len(archive), 8):
        results.append(run(candidates[i : i + 8], full, data=arena))
    metrics = np.concatenate(results)
    index = finalists(metrics)
    np.savez(
        "raw/tournament.npz",
        dna=candidates,
        metrics=metrics,
        chosen=-1 if index is None else index,
    )
    assert index is not None
    d = candidates[index]
    np.savez("raw/evo_dna.npz", dna=d)
    print(
        "selected",
        index,
        hashlib.sha256(Path("raw/evo_dna.npz").read_bytes()).hexdigest(),
        flush=True,
    )
    np.save("raw/validation_final.npy", assess(GEN, d))
    print("elapsed", time.monotonic() - start)


if __name__ == "__main__":
    main()

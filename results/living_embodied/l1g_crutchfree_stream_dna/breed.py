from sim import *
from concurrent.futures import ThreadPoolExecutor
import csv, time, json

# Bounded continuous phenotype: common to all neurons. No access to fault labels.
bounds = [
    (0.001, 0.035),
    (0.18, 0.72),
    (0.19, 0.55),
    (0.064, 0.175),
    (0.009, 0.095),
    (0.5, 9),
    (1, 16),
    (-1, 1),
    (3, 55),
    (-1, 1),
    (0.055, 0.43),
    (-1, 1),
    (-1.5, 1.5),
    (-2, 2),
    (0.001, 0.08),
    (0.001, 0.035),
    (0.0008, 0.055),
    (0.0, 2),
    (0.0, 6),
    (0.07, 0.7),
    (0.008, 0.12),
    (-2, 2),
    (-2, 2),
    (-2, 2),
    (-5, 5),
    (-0.94, 0.94),
    (-0.09, 0.09),
    (0.05, 1.8),
    (0.01, 0.91),
    (-0.7, 1.6),
    (0.18, 1.4),
]


def task(args):
    g, s, f = args
    return summary(life(g, s, f, train=True))


def farm(rounds=20, pop=32, run="d"):
    params()
    import torch

    assert "5080" in torch.cuda.get_device_name()
    torch.set_grad_enabled(False)
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(12)
    b = torch.tensor(bounds, device=device)
    mu = torch.zeros(len(b), device=device)
    sd = torch.ones_like(mu) * 1.4

    def draw(k):
        z = torch.randn((k, len(b)), generator=rng, device=device) * sd + mu
        y = b[:, 0] + (b[:, 1] - b[:, 0]) * z.sigmoid()
        for j in [0, 8, 10, 14, 15, 16, 20, 28]:
            y[:, j] = torch.exp(
                b[j, 0].log() + (b[j, 1].log() - b[j, 0].log()) * z[:, j].sigmoid()
            )
        return z, y

    for seed in range(1, 17):
        streams(seed, 9750)
    with (
        ThreadPoolExecutor(15) as pool,
        open("raw/" + run + ".jsonl", "w") as log,
        open("results/evolution_" + run + ".csv", "w") as curve,
    ):
        start = time.time()
        archive = []
        for gen in range(rounds + 1):
            z, y = draw(pop)
            if gen == 0:
                np.savez("raw/random_" + run + ".npz", dna=y[0].cpu().numpy())
            else:
                z[: len(keep)] = keep
                y[: len(keep)] = elite
            seeds = [(gen * 5 + i) % 12 + 1 for i in [0, 2, 4, 6, 8, 10]]
            fault = [(1, 3)] * 4 + [
                [(1, 7), (3, 5)][gen % 2],
                [(1,), (3,), (5,), (7,)][gen % 4],
            ]
            candidates = y.cpu().numpy()
            stats = list(
                pool.map(
                    task, [(g, s, f) for g in candidates for s, f in zip(seeds, fault)]
                )
            )
            raw = torch.tensor(
                [
                    [
                        v["pure"],
                        v["noisy"],
                        v["pcap"],
                        v["updates"],
                        v["storm"],
                        v["lag"],
                        v["restore"],
                        v["fallen"],
                    ]
                    for v in stats
                ],
                device=device,
                dtype=torch.float32,
            ).reshape(pop, 6, 8)
            pure, noisy, cap, upd, storm, lag, restore, fallen = raw.unbind(-1)
            fit = (
                0.68 * pure
                + 0.24 * noisy
                + 2 * cap
                - 200 * upd
                - 36 * storm
                - 20 * (lag / 200).clamp(max=3)
                + 0.06 * restore
                - 100 * fallen
            )
            score = (
                fit * torch.tensor([0.21, 0.21, 0.21, 0.21, 0.08, 0.08], device=device)
            ).sum(1)
            idx = score.argsort(descending=True)[: pop // 4]
            keep, elite = z[idx], y[idx]
            mu = 0.28 * mu + 0.72 * keep.mean(0)
            sd = (0.38 * sd + 0.62 * keep.std(0)).clamp(0.38, 1.65)
            ix = int(idx[0])
            champ = candidates[ix]
            archive.append(champ.copy())
            if gen == rounds:
                finals = np.unique(np.vstack([elite.cpu().numpy(), archive]), axis=0)
                games = [(s, (1, 3)) for s in range(1, 13)] + [
                    (1, (1, 7)),
                    (4, (3, 5)),
                    (7, (3,)),
                    (10, (5,)),
                ]
                audit = list(
                    pool.map(task, [(g, s, f) for g in finals for s, f in games])
                )
                a = torch.tensor(
                    [
                        [
                            v["pure"],
                            v["noisy"],
                            v["pcap"],
                            v["updates"],
                            v["storm"],
                            v["lag"],
                            v["restore"],
                            v["fallen"],
                        ]
                        for v in audit
                    ],
                    device=device,
                    dtype=torch.float32,
                ).reshape(len(finals), 16, 8)
                pure, noisy, cap, upd, storm, lag, restore, fallen = a.unbind(-1)
                fit = (
                    0.68 * pure
                    + 0.24 * noisy
                    + 2 * cap
                    - 200 * upd
                    - 36 * storm
                    - 20 * (lag / 200).clamp(max=3)
                    + 0.06 * restore
                    - 100 * fallen
                )
                ranking = (
                    fit * torch.tensor([0.07] * 12 + [0.04] * 4, device=device)
                ).sum(1)
                win = int(ranking.argmax())
                champ = finals[win]
                with open("raw/finals.json", "w") as f:
                    json.dump(
                        dict(
                            finals=finals.tolist(),
                            games=games,
                            stats=audit,
                            scores=ranking.tolist(),
                            winner=win,
                        ),
                        f,
                    )
            valid = list(pool.map(task, [(champ, s, (1, 3)) for s in range(13, 17)]))
            row = dict(
                gen=gen,
                mean_fitness=score.mean().item(),
                best_fitness=score[ix].item(),
                **{"val_" + k: np.mean([v[k] for v in valid]) for k in valid[0]},
            )
            if gen == 0:
                writer = csv.DictWriter(curve, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            curve.flush()
            print(
                run,
                gen,
                round(time.time() - start, 1),
                *[
                    f"{row[k]:.2f}"
                    for k in (
                        "mean_fitness",
                        "best_fitness",
                        "val_noisy",
                        "val_pure",
                        "val_storm",
                        "val_lag",
                        "val_duty",
                    )
                ],
                flush=True,
            )
            log.write(
                json.dumps(
                    dict(
                        gen=gen,
                        device=torch.cuda.get_device_name(),
                        seeds=seeds,
                        fault=fault,
                        pop=candidates.tolist(),
                        stats=stats,
                        scores=score.tolist(),
                        winner=ix,
                        valid=valid,
                    )
                )
                + "\n"
            )
            log.flush()
            np.savez(f"raw/{run}{gen}.npz", dna=champ)

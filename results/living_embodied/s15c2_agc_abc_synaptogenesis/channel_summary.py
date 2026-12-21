"""Descriptive only. Injury labels are applied offline to the saved bitmaps."""

from analysis import np, bodies, features, fields, R, csvtext


def rows():
    cases = dict(zip(fields[:6], (10, 160, 0, 40, 32, 170)))
    with np.load(R / "blind_sensors.npz") as z:
        for body, (n, fs) in bodies.items():
            if body == "ABA":
                continue
            for f in fs:
                cut = np.array([bool(cases[f] & (1 << i)) for i in range(n)])
                for label, sel in [("cut", cut), ("connected", ~cut)]:
                    if not sel.any():
                        continue
                    for t in (60, 270, 330):
                        vals = z[f][:, t // 30, :][:, sel]
                        opened = (vals[:, :, None] >> np.arange(36, dtype="uint64")) & 1
                        yield dict(
                            body=body,
                            field=f,
                            seconds=t,
                            group=label,
                            channels=int(sel.sum()),
                            seeds=len(vals),
                            mean_active=opened.sum(2).mean(),
                            **dict(zip(features, opened.mean((0, 1)))),
                        )


def per_seed():
    for split, first, count, bodies_in_split in [
        ("dev", 8001, 8, [8, 6]),
        ("blind", 8101, 32, [8, 6, 12]),
    ]:
        with np.load(R / (split + "_sensors.npz")) as z:
            for arm in "BC":
                for n in bodies_in_split:
                    for seed in range(first, first + count):
                        raw, norm = np.sqrt(z[f"{arm}_{n}_{seed}"])
                        yield dict(
                            split=split,
                            arm=arm,
                            channels=n,
                            seed=seed,
                            raw_ratio=raw.max() / raw[:16].mean(),
                            agc_ratio=norm.max() / norm[:16].mean(),
                            rhythm=norm[:16].mean(),
                            maximum=norm.max(),
                            peak_feature=features[norm.argmax()],
                        )


if __name__ == "__main__":
    (R / "channels.csv").write_text(csvtext(list(rows())))
    (R / "agc_per_seed.csv").write_text(csvtext(list(per_seed())))

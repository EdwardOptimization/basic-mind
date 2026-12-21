"""Descriptive summaries only. Each observation is a life x feature, across all channels."""

from analysis import R, bodies, features, np, csvtext


def descriptive():
    rows = []
    with np.load(R / "blind_structural.npz") as z:
        for body, (n, fs) in bodies.items():
            for field in fs:
                tensor = z[field]
                assert tensor.shape == (32, 18 if field == "ABA" else 12, 36, 5)
                for j, name in enumerate(features):
                    a = tensor[:, :, j, :]
                    pos = a[:, :, 3].sum(1) > 0
                    rows.append(
                        dict(
                            body=body,
                            field=field,
                            j=j,
                            feature=name,
                            seeds=32,
                            ever_sprouted_lives=int(pos.sum()),
                            ever_fraction=pos.mean(),
                            births=int(a[:, :, 3].sum()),
                            prunes=int(a[:, :, 4].sum()),
                            active_60=int(a[:, 2, 0].sum()),
                            active_270=int(a[:, 9, 0].sum()),
                            sprouts_60_270=int(a[:, 3:10, 3].sum()),
                            prunes_60_270=int(a[:, 3:10, 4].sum()),
                            gate_270=a[:, 9, 1].sum() / (32 * n),
                            abs_mw_270=a[:, 9, 2].sum() / (32 * n),
                        )
                    )
    return csvtext(rows)


if __name__ == "__main__":
    (R / "sprout_events.csv").write_text(descriptive())

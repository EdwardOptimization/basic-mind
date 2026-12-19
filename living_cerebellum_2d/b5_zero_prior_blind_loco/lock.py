from soup_step import B1
from dev import *
from scipy.stats import t as student


def calibration():
    v = np.stack(
        [[np.load(f"dev/{s}_{n}.npz")["data"][..., 0] for s in (1, 2)] for n in (3, 4)]
    ).astype(float)
    x = v[:, :, 300:].mean(2)
    lower = x.mean(-1) - student.ppf(0.975, 23) * x.std(-1, ddof=1) / np.sqrt(24)
    net = v.sum(2).mean(-1) * 0.02
    score = lower.reshape(2, 2, -1, 2).min((0, 1, 3))
    valid = (score > 20) & (net.reshape(2, 2, -1, 2).min((0, 1, 3)) > 0)
    print(
        "min lower",
        score,
        "min mean",
        x.mean(-1).reshape(2, 2, -1, 2).min((0, 1, 3)),
        "min net",
        net.reshape(2, 2, -1, 2).min((0, 1, 3)),
    )
    assert valid.any()
    return dict(
        chosen=grid[np.where(valid, score, -np.inf).argmax()],
        grid=grid,
        mean=x.mean(-1).tolist(),
        lower=lower.tolist(),
        net=net.tolist(),
    )


if __name__ == "__main__":
    cfg = calibration()
    paths = (
        list(Path(".").glob("*.py"))
        + list(Path("dev").glob("*.npz"))
        + [
            Path("LOCK.md"),
            B1 / "soup_env.py",
            Path("../b1d_surprise_nlms/frozen.json"),
        ]
        + [B1 / f"raw/{s}_NoZ.pt" for s in range(31, 36)]
        + [Path(f"../b1c_residual_fastweights/raw/dev{s}.pt") for s in (1, 2)]
    )
    cfg.update(sha={str(p): sha(p) for p in paths}, cases=list(cases()), arms=arms)
    with open("frozen.json", "x") as f:
        json.dump(cfg, f, indent=2)
    print(cfg["chosen"])

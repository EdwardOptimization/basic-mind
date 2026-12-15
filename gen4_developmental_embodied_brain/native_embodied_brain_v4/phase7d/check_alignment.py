"""Four-block cross-check on training images only, after common 200-step calibration."""

import json
import os
import numpy as np
import torch
from torch import nn

from .budget import examples, backbone
from .collect import FULL, CACHE
from .grounding import fit_xy, ground, photo_arrays, moments, silhouettes
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import (
    call_preserving_global_rng,
    init_module_local,
)


def motor_probe(seed):
    net = call_preserving_global_rng(
        lambda: nn.Sequential(
            nn.Linear(20, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 2)
        )
    )
    init_module_local(net, seed)
    return net


def run():
    _, (inf, multi, relay) = examples(FULL)
    del relay
    vis = backbone()
    vis.load_state_dict(torch.load(CACHE / FULL / "calibration.pt", weights_only=True)["model"])
    # Use the same visual layout group across jitters, from public colored pixels.
    palette, _, _ = ground(inf, multi)

    # For an exact block split, use only the public batch sizes of the generic collector.
    def chunks(n):
        n_per, extra = divmod(n, 24)
        return np.repeat(np.arange(24), [n_per + (k < extra) for k in range(24)])

    folds = np.random.default_rng(375).permutation(24) % 4
    stats = []
    for fold in range(4):
        (i_train, i_dev), (a_train, a_dev) = [
            (
                [o for k, o in zip(folds[chunks(len(batch))], batch) if k != fold],
                [o for k, o in zip(folds[chunks(len(batch))], batch) if k == fold],
            )
            for batch in (inf, multi)
        ]
        seed = 112 + fold
        model = motor_probe(seed)
        fit = fit_xy(
            model,
            vis,
            i_train,
            a_train,
            "cuda",
            seed,
            int(os.getenv("XY_EPOCHS", "90")),
            int(os.getenv("XY_REPEATS", "12")),
        )
        for group in (i_dev, a_dev):
            p, lin = palette, np.asarray(fit["lin"])
            frame, cue = photo_arrays(group)
            proxy = moments(frame, (silhouettes(frame, p) * cue[:, None, None, :]).sum(-1)) @ lin
            with torch.no_grad():
                c = torch.tensor(cue)
                pred = model(
                    torch.cat([c, vis.encode_features(torch.tensor(frame).flatten(1), c)], 1)
                ).numpy()
            for j in (
                np.array_split(np.arange(len(group)), 6) if group is a_dev else [np.arange(len(group))]
            ):
                stats.append(
                    dict(
                        fold=fold,
                        multi=group is a_dev,
                        n=len(j),
                        x=abs(pred[j, 0] - proxy[j, 0]).mean(),
                        y=abs(pred[j, 1] - proxy[j, 1]).mean(),
                        goal=proxy[j, 1].mean(),
                        u=float(pred[j, 1].mean()),
                        match=float(np.mean(np.sign(pred[j, 1]) == np.sign(proxy[j, 1]))),
                    )
                )
        print(fold, fit["motor_error_xy"], flush=True)
    for k in [False, True]:
        subset = [s for s in stats if s["multi"] == k]
        print("multi", k, "mean", np.mean([[s["x"], s["y"], s["match"]] for s in subset], axis=0))
    print(json.dumps(stats))


if __name__ == "__main__":
    run()

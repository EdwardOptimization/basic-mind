"""One independent calibration per native arm with the same local seed."""

import torch

from .collect import CACHE, SEED, FULL, FLAT, UNC
from .budget import backbone, calibrated, examples, protect_rng, state_copy


def prepare(arm, root=CACHE, device="cuda"):
    vis = backbone(root)
    ledger, (inf, multi, _) = examples(arm, root)
    del _
    stats = calibrated(vis, inf + multi, SEED + 1012, device)
    print(arm, stats, flush=True)
    return dict(model=state_copy(vis), stats=stats)


if __name__ == "__main__":
    for name in (FULL, FLAT, UNC):
        path = CACHE / name / "calibration.pt"
        if path.exists():
            raise FileExistsError(path)
        torch.save(protect_rng(prepare, name), path)

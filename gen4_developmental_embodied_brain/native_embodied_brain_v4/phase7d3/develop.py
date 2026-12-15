"""Independent, isolated optimization for one developmental arm."""

import argparse
import torch
from .budget import protect_rng
from .collect import CACHE, FULL, FLAT, UNC
from .v4_7d3_trainer import first_sleep, second_sleep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=(FULL, FLAT, UNC))
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    fit = second_sleep if args.final else first_sleep
    path = CACHE / args.arm / ("learner.pt" if args.final else "first_sleep.pt")
    if path.exists():
        raise FileExistsError(path)
    torch.save(protect_rng(fit, args.arm), path)


if __name__ == "__main__":
    main()

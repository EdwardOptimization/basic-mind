import numpy as np


def dev():
    # S1 error in fixed units of .5 m or 1 posture unit
    return {
        lr: float(
            np.mean(
                [
                    np.load(f"dev{lr}/{b}_3_{s}.npz")["error"][3900:4500].mean()
                    * (1 if b else 2)
                    for b in range(2)
                    for s in (1, 2)
                ]
            )
        )
        for lr in [".0003", ".001", ".003"]
    }


if __name__ == "__main__":
    print(dev())

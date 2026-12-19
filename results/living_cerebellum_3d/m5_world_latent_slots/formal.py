from run_m5 import *
from train_m5 import train
from soup_3d_m5 import data
import hashlib


def check():
    cfg = json.loads(Path("frozen.json").read_text())
    for file, digest in cfg["locked"].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest
    return cfg["winner"]


def forbid(*args, **kw):
    raise RuntimeError("deployment gradient")


if __name__ == "__main__":
    hp = check()
    for seed in range(31, 36):
        data(seed)
        train(seed)
    t.autograd.backward = t.autograd.grad = t.Tensor.backward = forbid
    with t.no_grad():
        for seed in range(31, 36):
            for name in names:
                f = run(seed, name, [hp] * 4)
                np.savez(f"raw/{seed}_{name}.npz", **f)
                print(
                    seed,
                    name,
                    f["depth"].max(),
                    t.cuda.max_memory_reserved(),
                    flush=True,
                )

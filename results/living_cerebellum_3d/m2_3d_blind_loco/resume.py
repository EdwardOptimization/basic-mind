"""Run only missing batches. Preserve original exception, log all guard components."""

from run_m2 import *
import traceback

original = Body.obs


def diagnose(self):
    try:
        return original(self)
    except AssertionError:
        d = self.d
        print(
            "M1 observation guard",
            d.time,
            "qpos",
            d.qpos,
            "qvel",
            d.qvel,
            "warnings",
            d.warning.number,
            flush=True,
        )
        raise


@t.no_grad()
def resume():
    for f, v in json.load(open("frozen.json")).items():
        assert sha(f) == v
    Body.obs = diagnose
    for seed in range(31, 36):
        net = init(seed)
        for name in names:
            if Path(f"raw/{seed}_{name}.npz").exists():
                continue
            print("pending", seed, name, flush=True)
            try:
                run(name, seed, net)
            except AssertionError:
                traceback.print_exc()


if __name__ == "__main__":
    resume()

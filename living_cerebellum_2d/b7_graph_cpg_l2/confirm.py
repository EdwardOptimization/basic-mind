"""Replay all five arms' actual commands through the transition from rest."""

from run_b7 import *
from retained import Env
import time


@t.no_grad()
def confirm():
    for seed in range(31, 36):
        for label in labels[-2:]:
            p = Path(f"raw/{seed}_{label}.npz")
            while not p.exists():
                time.sleep(2)
            time.sleep(0.3)
            with np.load(p) as d:
                n = int(label[-1])
                env = Env(5000000 + 1000 * seed + n, n, 5, tree(n), True)
                vel = []
                dx = []
                red = []
                for i, u in enumerate(t.tensor(d["cmd"], device=D)):
                    x = env.x.clone()
                    z = env.advance(i, u.flatten(0, 1)).view(5, 24, n, 8)
                    vel.append(z[..., 1])
                    dx.append((env.x - x).view(5, 24))
                    red.append((reflex(z) >= 0.5).float())
                for k, seq in [("speed", vel), ("dx", dx), ("red", red)]:
                    assert t.stack(seq).cpu().numpy().tobytes() == d[k].tobytes()
                print(seed, label, sha(p), "exact", flush=True)
                check_mode()


if __name__ == "__main__":
    with t.cuda.stream(t.cuda.Stream()):
        confirm()

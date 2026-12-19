from run_b7 import *
from retained import Env


@t.no_grad()
def physics():
    check_mode()
    original = {}
    exec((B1 / "soup_env.py").read_text(), original)
    errors = {}
    for label in labels:
        n = int(label[-1])
        p = tree(n)
        inj = label.startswith("Joint")
        world = 5000000 + 31000 + n
        env = Env(world, n, 1, p, inj)
        hist = [env.s.clone()]
        commands = []
        energies = []
        for i, cmd in enumerate(env.U.transpose(0, 1)):
            hist.append(env.advance(i, cmd))
            commands.append(env.actions[-1].clone())
            energies.append(env.E[-1].clone())
        s, u, A, hit, E, *_ = original["sim"](
            world, n, B, 1000, "JointLock" if inj else "", p
        )
        errors[label] = max(
            float((a - b).abs().max())
            for a, b in [
                (t.stack(hist), s),
                (t.stack(commands), u),
                (env.hit, hit),
                (t.stack(energies), E),
                (env.A, A),
            ]
        )
        print(label, errors[label], flush=True)
        assert errors[label] == 0
        if Path("raw/31_" + label + ".npz").exists():
            assert np.array_equal(
                hit.cpu().numpy(), np.load("raw/31_" + label + ".npz")["hit"]
            )
    check_mode()
    return errors


if __name__ == "__main__":
    with t.cuda.stream(t.cuda.Stream()):
        physics()

from train_eval_m1 import *
import os


def place(b):
    d = b.d
    depth = max([0.0] + [-c.dist for c in d.contact])
    if any(-c.dist > b.m.geom_size[max(c.geom), 0] for c in d.contact):
        d.qpos[2] += depth
        mj.mj_forward(b.m, d)
        return float(depth)
    return 0.0


def inventory():
    bad = []
    for name in zoo:
        for split, num in (
            [(1, 48)] * (name in tiny)
            + [(2, 32)]
            + [(3, 16)] * (name in ["Snake6", "Quad8", "Hex12"])
        ):
            for seed in range(31, 36):
                for k in range(num):
                    b = Body(name, seed, split, k)
                    dz = place(b)
                    if dz:
                        assert split == 2 and name in ["Snake6", "Snake8"]
                        bad.append([name, seed, k, dz])
    return bad


@t.no_grad()
def supplement():
    guard()
    bad = inventory()
    Path("supplement/shifts.json").write_text(json.dumps(bad, indent=2))
    init = Body.__init__

    def fixed(self, *args):
        init(self, *args)
        place(self)

    Body.__init__ = fixed
    for seed in range(31, 36):
        nets = [read(seed, k) for k in ["SymNorm3D", "DirSum3D"]]
        os.chdir("supplement")
        for name in ["Snake6", "Snake8"]:
            opened(name, seed, nets, False)
        os.chdir("..")
        print(seed, t.cuda.max_memory_reserved(), flush=True)


if __name__ == "__main__":
    supplement()

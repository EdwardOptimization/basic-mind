from soup_3d_m9 import *


def check():
    out = {}
    for name in zoo:
        for seed in (1, 2):
            key = name, seed, 0, 0
            b = Batch([key])
            w = b.ws[0]
            assert (w.m.geom_conaffinity[1:] == 3).all()
            l = np.stack([b.step(b.mask * 0)[1][0] for _ in range(1500)])
            speed = float(abs(w.d.qvel).max())
            c = Batch([key, key])
            v = c.mask * 0
            v[:, 1] = [0.4, -0.4]
            for _ in range(6):
                s, _ = c.step(v)
            diff = float(s[0, 1, 0] - s[1, 1, 0])
            out[name + str(seed)] = dict(
                speed=speed,
                flip=diff,
                start=w.start,
                maxmm=l[:, 0].max() * 1000,
                contacts=l[:, 1].sum(),
            )
            Path("dev/" + name + str(seed) + ".xml").write_text(w.xml)
    print(out)
    Path("physics_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    check()

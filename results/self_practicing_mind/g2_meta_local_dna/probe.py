import csv, torch as t
from dna import step


def probe():
    p = t.load("raw/evolved_dna.pt", weights_only=True)
    for mod in [0.0, 0.5, 1.0]:
        for case, seq in enumerate(
            [
                [100.0, -100.0] * 32,
                [1.0, -1.0] * 32,
                [1.0] * 64,
                [-1.0] * 64,
                [1.0] * 32 + [0.0] * 32,
                [1.0] * 32 + [-1.0] * 32,
                [100.0] * 64,
                [100.0, -100.0] * 32
                + [1.0] * 64
                + [-1.0] * 64
                + [0.0] * 64
                + [1.0] * 32
                + [-1.0] * 32,
            ]
        ):
            h = t.zeros(1, 1, 3)
            w = t.zeros(1, 1)
            for i, g in enumerate(seq):
                z, h = step(p, w, t.full_like(w, g), h, t.full_like(w, mod), 0.002)
                dw = (z - w).item()
                yield [
                    mod,
                    case,
                    i,
                    g,
                    dw,
                    -dw / g if g else None,
                    *h.flatten().tolist(),
                    z.item(),
                ]
                w = z


if __name__ == "__main__":
    with open("results/dna_probe.csv", "w") as f:
        log = csv.writer(f)
        log.writerow("mod case tick g dw gain odd even0 even1 w".split())
        log.writerows(probe())

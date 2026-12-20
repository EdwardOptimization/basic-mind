import csv, torch as t
from dna import step


def probe():
    p = t.load("raw/evolved_dna.pt", weights_only=True)[None]
    h = t.zeros(1, 1, 2)
    w = t.zeros(1, 1)
    for j, g in enumerate([100.0, -100.0] * 32 + [1.0] * 64 + [0.0] * 64 + [-1.0] * 64):
        z, h = step(p, w, t.full_like(w, g), h, t.full_like(w, 0.5), 0.002)
        dw = (z - w).item()
        yield [j, g, dw, -dw / g if g else None, *h.flatten().tolist(), z.item()]
        w = z


if __name__ == "__main__":
    with open("results/dna_probe.csv", "w") as f:
        log = csv.writer(f)
        log.writerow("tick g dw gain h1 h2 w".split())
        log.writerows(probe())

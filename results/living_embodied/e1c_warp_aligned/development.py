from isolate import guard

guard()
from sim import *
import hashlib, json
from pathlib import Path


def dev():
    assert not Path("raw/EvoDNA-WarpAligned.npz").exists()
    seeds = range(101, 109)
    d = np.load("raw/evo_dna_warp_aligned.npz")["dna"]
    data = weather(seeds, 16500)
    for mode, name in enumerate(["EvoDNA-WarpAligned", "Explore-Frozen", "Frozen-Base"]):
        a, t = run(d, seeds, mode=mode, trace=True, data=data)
        np.savez_compressed("raw/" + name + ".npz", metrics=a[0], trace=t[0], dna=d)
    ds = np.stack(
        [decode(np.random.default_rng(80000 + s).normal(0, 0.36, 52)) for s in seeds]
    )
    result = [run(d, [s], trace=True) for d, s in zip(ds, seeds)]
    np.savez_compressed(
        "raw/RandomDNA.npz",
        metrics=np.vstack([x[0][0] for x in result]),
        trace=np.vstack([x[1][0] for x in result]),
        dna=ds,
    )
    print(hashlib.sha256(Path("raw/evo_dna_warp_aligned.npz").read_bytes()).hexdigest())


if __name__ == "__main__":
    dev()

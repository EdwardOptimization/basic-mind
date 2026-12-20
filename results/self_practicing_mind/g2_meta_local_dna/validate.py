import torch as t
import meta_arena as arena
import numpy as np
import pandas as pd
import json
from pathlib import Path

t.cuda.set_per_process_memory_fraction(
    2.49 * 2**30 / t.cuda.get_device_properties(0).total_memory
)
gate = json.loads(Path("results/arena_gate.json").read_text())
curve = pd.read_csv("results/breeding_curve.csv")
for rule in ["adam", "passive"]:
    z = arena.life(gate["seed"], rule)
    assert z.shape == (4, 40, 32, 2)
    for key, x in [
        ("mean", z.mean((1, 2))),
        ("early", z[:, :10].mean((1, 2))),
        ("late", z[:, -10:].mean((1, 2))),
        ("bodies", z.mean(1)),
    ]:
        np.testing.assert_allclose(x.cpu(), gate[rule][key], atol=1e-6)
for key in ["adam", "ecm", "random", "evolved"]:
    p = None
    if key in ["random", "evolved"]:
        p = t.load("raw/" + key + "_dna.pt", weights_only=True).cuda()
    z = (
        arena.life(81002, key if p is None else "dna", p)
        .mean((1, 2))
        .sum(1)
        .cpu()
        .numpy()
    )
    if key == "evolved":
        np.testing.assert_allclose(
            z, curve.loc[curve.val.idxmin(), ["s1", "s2", "s3", "s4"]], atol=1e-6
        )
        np.testing.assert_allclose(z.mean(), curve.val.min(), atol=1e-6)
    else:
        np.testing.assert_allclose(z.mean(), curve[key], atol=1e-6)
print("Synthetic replay passed")

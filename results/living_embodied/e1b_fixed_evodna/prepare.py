from isolate import guard
guard()
import sys, hashlib, torch, numpy as np
from pathlib import Path

import types
quad_env = types.ModuleType("quad_env")
exec(Path("../l1e_lowdim_synergy_stream/quad_env.py").read_text(),vars(quad_env))

p = Path("../l1b_living_quadruped/raw/warm.pt")
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == "d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d"
)
c = torch.load(p, map_location="cpu", weights_only=True)
Path("raw/quad.xml").write_text(quad_env.xml())
with open("raw/net.bin", "wb") as f:
    for t in [*c["actor"].values(), *c["pred"].values(), c["scale"], c["err"]]:
        t.numpy().astype("<f").tofile(f)

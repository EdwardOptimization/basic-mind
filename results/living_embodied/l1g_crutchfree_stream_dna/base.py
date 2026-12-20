import sys, os, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
assert ROOT == Path.cwd()
for k in ["TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "CUDA_CACHE_PATH"]:
    os.environ[k] = str(ROOT / ".tmp")
for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "1"
QUAD = ROOT.parent / "l1e_lowdim_synergy_stream/quad_env.py"
WARM = ROOT.parent / "l1b_living_quadruped/raw/warm.pt"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wall(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0]))
        if "basic_mind" in str(p.absolute()):
            p = p.resolve()
            if not p.is_relative_to(ROOT) and p not in [QUAD, WARM]:
                raise PermissionError(str(p))


sys.dont_write_bytecode = True
sys.addaudithook(wall)
assert sha(WARM) == "d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d"
assert sha(QUAD) == "ea45d91422cefb2437b71c59b9cf798cb4af82e05b5148f98ff9ae8f7321d13a"
import numpy as np, mujoco as mj
import types

env = types.ModuleType("quad")
exec(compile(QUAD.read_bytes(), str(QUAD), "exec"), env.__dict__)
Quad = env.Quad


def weights():
    import torch

    ck = torch.load(WARM, map_location="cpu", weights_only=True)
    return np.concatenate(
        [x.numpy().ravel() for k in ("actor", "pred") for x in ck[k].values()]
        + [ck["scale"].numpy()]
    )


def weather(s, n):
    r = np.random.default_rng(20000 + s)
    k = np.ones((n, 1))
    k[1500:3000] = 10
    return (r.normal(size=(n, 38)) * 0.0005 * k).astype("f"), r.normal(
        size=(n, 3)
    ) * 0.2 * k

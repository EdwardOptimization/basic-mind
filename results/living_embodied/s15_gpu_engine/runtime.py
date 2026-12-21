"""Process and cache isolation. Import before numerical libraries."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
for key, path in dict(
    HOME="home",
    TMPDIR="tmp",
    WARP_CACHE_PATH="cache/warp",
    XDG_CACHE_HOME="cache",
    MPLCONFIGDIR="cache/mpl",
    CUDA_CACHE_PATH="cache/cuda",
).items():
    os.environ[key] = str(ROOT / path)
    (ROOT / path).mkdir(exist_ok=True, parents=True)
XML = ROOT.parent / "e3_scale500k_multimorph/raw"
B2 = ROOT.parent / "s15b2_exam_formal_showdown"
CHAMP = ROOT / "raw/gpu_evolved_b2_champ.npz"

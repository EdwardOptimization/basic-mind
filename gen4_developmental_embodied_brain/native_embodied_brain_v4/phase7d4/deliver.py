"""Colab front-end. Expect JOB to be prepended by launch_dual.sh. No lease operations."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile

root = Path("/content") / JOB
if "CHUNKS" in globals():
    package = Path(str(root) + ".tgz")
    package.write_bytes(b"".join(Path(f"{root}.{i:02d}").read_bytes() for i in range(CHUNKS)))
    assert hashlib.sha256(package.read_bytes()).hexdigest() == EXPECTED
    print("VERIFIED", EXPECTED)
else:
    # Second invocation, after the upload receipt.
    pass
root.mkdir(exist_ok=False)
with tarfile.open(str(root) + ".tgz", 'r:gz') as src:
    src.extractall(root, filter="data")
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
subprocess.run([sys.executable, "-Bu", "meta_worker.py", "--output", "../out",
                "--lineages", "0", "6", "7", "8", "9", "10", "11"], cwd=root/"inputs", env=env, check=True)
archive = Path(str(root) + "_return.tgz")
with tarfile.open(archive, mode="x:gz") as z:
    z.add(root/"out", "cloud")
print("D4_DIGEST", hashlib.sha256(archive.read_bytes()).hexdigest())

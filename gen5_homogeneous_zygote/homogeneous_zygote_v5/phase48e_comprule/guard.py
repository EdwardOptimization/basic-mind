"""Reader for the publication. Private run management is excluded.

The archived scoring and world definitions import these names. This adapter
prevents accidental writes through their file helpers. Use the release verifier
from the Gen 5 directory for the standalone ledger checks.
"""
from pathlib import Path
import hashlib
import json

SRC = Path(__file__).resolve().parent
OUT = SRC.parents[1] / "results" / "homogeneous_zygote_v5" / SRC.name


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.loads(json.dumps(value, allow_nan=False))


def save(*args, **kwargs):
    raise RuntimeError("Read-only release. Use scripts/verify_capacity.py.")


exclusive = save


def single_blas():
    """Thread counts are a caller setting in the published source."""

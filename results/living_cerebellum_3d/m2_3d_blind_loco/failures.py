import json
from pathlib import Path


def failures(seed, morph):
    p = Path(f"failure_{seed}_{morph}.json")
    return json.loads(p.read_text()) if p.exists() else []

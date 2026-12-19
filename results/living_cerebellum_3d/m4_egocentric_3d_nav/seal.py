import hashlib
from pathlib import Path

files = sorted(
    p
    for p in Path().rglob("*")
    if p.is_file()
    and not p.parts[0].startswith((".", "torchinductor"))
    and p.name != "checksums.sha256"
)
Path("checksums.sha256").write_text(
    "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in files)
)

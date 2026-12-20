from pathlib import Path
from freeze import digest

files = [
    p
    for p in sorted(Path(".").rglob("*"))
    if p.is_file()
    and not any(x.startswith(".") or x == "__pycache__" for x in p.parts)
    and p.name not in ("checksums.sha256", "verify.log")
]
Path("checksums.sha256").write_text("".join(f"{digest(p)}  {p}\n" for p in files))

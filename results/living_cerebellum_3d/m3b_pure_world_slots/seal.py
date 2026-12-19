from audit import *

paths = [
    p
    for p in Path(".").rglob("*")
    if p.is_file()
    and not p.parts[0].startswith(".")
    and p.parts[0] not in {"checksums.sha256", "torchinductor_quyaonan", "__pycache__"}
]
Path("checksums.sha256").write_text(
    "".join(f"{digest(p)}  {p}\n" for p in sorted(paths))
)

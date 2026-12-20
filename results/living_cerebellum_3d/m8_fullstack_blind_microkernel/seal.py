from pathlib import Path
from soup_3d_m8 import sha

files = sorted(
    p
    for p in Path(".").rglob("*")
    if p.is_file()
    and not str(p).startswith((".mpl/", "torchinductor", "__pycache__"))
    and p.name not in ("checksums.sha256", "verify.log")
)
Path("checksums.sha256").write_text("".join(f"{sha(p)}  {p}\n" for p in files))

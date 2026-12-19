from pathlib import Path
from hashlib import file_digest

paths = sorted(
    p for p in Path(".").rglob("*") if p.is_file() and p.name != "checksums.sha256"
)
with open("checksums.sha256", "w") as output:
    for p in paths:
        with p.open("rb") as f:
            print(file_digest(f, "sha256").hexdigest(), p, sep="  ", file=output)

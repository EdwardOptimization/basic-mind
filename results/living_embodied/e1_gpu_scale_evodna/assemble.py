import csv
from pathlib import Path

out = Path("results/evolution.csv")
first = Path("results/primary.csv")
if not first.exists():
    assert len(out.read_text().splitlines()) == 162
    first.write_bytes(out.read_bytes())
with out.open("w", newline="") as f:
    w = csv.writer(f)
    for phase, p in [("primary", first), ("restart", Path("results/continuation.csv"))]:
        with p.open() as inp:
            r = csv.reader(inp)
            head = next(r)
            if phase == "primary":
                w.writerow(head + ["phase"])
            else:
                next(r)
            for row in r:
                w.writerow(row + [phase])

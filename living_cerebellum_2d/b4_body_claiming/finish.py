from plot import draw
from verify import *

tables = compute()
for key, value in tables.items():
    value.to_csv(f"results/{key}.csv", index=False)
draw(tables)
evidence = audit()
Path("results/audit.json").write_text(json.dumps(evidence, indent=2))
Path("REPORT.md").write_text(render(tables, evidence))
Path("checksums.sha256").write_text(manifest())

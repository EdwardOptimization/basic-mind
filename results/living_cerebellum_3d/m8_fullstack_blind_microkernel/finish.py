import json
from pathlib import Path
import verify, analysis

analysis.generate()
assert verify.code()
verify.intervention()
audit = verify.audit()
print(audit)
Path("results/audit.json").write_text(json.dumps(audit, indent=2))
import sys
sys.path.insert(0, str(Path.cwd()))
from report import render

Path("REPORT.md").write_text(render())

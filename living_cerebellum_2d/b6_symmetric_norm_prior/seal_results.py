from verify import manifest,sha
from pathlib import Path
assert Path('REPORT.md').exists() and Path('results/audit.json').exists()
Path('checksums.sha256').write_text(''.join(f'{sha(p)}  {p}\n' for p in manifest()))

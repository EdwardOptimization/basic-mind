from pathlib import Path
import hashlib,json
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require_lock():
 doc=Path('LOCK.md').read_text()
 assert digest('LOCK.md')==Path('raw/seal.txt').read_text().strip()
 assert json.loads(Path('results/precheck.json').read_text())['passed'] is True
 for line in doc.split('~~~')[1].strip().splitlines():
  h,k=line.split('  ')
  assert digest(k)==h,k

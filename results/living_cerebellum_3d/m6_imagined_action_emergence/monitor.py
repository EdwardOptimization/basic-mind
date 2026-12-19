import time,subprocess
from pathlib import Path
while len(list(Path('raw').glob('*.npz')))<100 or Path('formal.log').read_text().count('raw/')<100:
 if 'Traceback' in Path('formal.log').read_text():raise SystemExit('formal failure')
 time.sleep(4)
subprocess.run(['bash','finalize.sh'],check=True)

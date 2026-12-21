"""Emit only completed runs, final evaluation and errors from the training log."""
from pathlib import Path
import time,sys
log=Path('execution.log')
while True:
 if Path(sys.argv[1]).exists():break
 if any(t in log.read_text() for t in ['Traceback','Aborted','Error:','Killed','failed.']):raise RuntimeError(log.read_text()[-650:])
 time.sleep(3)
print(log.read_text().splitlines()[-1],flush=True)

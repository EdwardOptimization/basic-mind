from pathlib import Path
from time import sleep
import sys
log=Path('train.log')
last=0
while True:
 lines=log.read_text().splitlines() if log.exists() else []
 if len(lines)>last:
  last=len(lines)
  if any('Error' in s or 'failed' in s or 'Traceback' in s for s in lines[-4:]) or Path('exit.status').exists():
   print(lines[-4:]);break
  if last%40==0 and last<=320:print(lines[-1],flush=True)
 if Path('exit.status').exists():
  print(Path('exit.status').read_text());break
 sleep(3)

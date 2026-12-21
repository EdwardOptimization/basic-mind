from pathlib import Path
import time,os
p=Path('train.log')
n=0
while True:
 lines=p.read_text().splitlines()
 if lines and ('Frozen' in lines[-1] or 'Traceback' in p.read_text() or len(lines)//25>n):
  print(time.ctime(),lines[-1],flush=True)
  n=len(lines)//25
  if 'Frozen' in lines[-1] or 'Traceback' in p.read_text():break
 if time.time()-p.stat().st_mtime>180:
  print('stalled',flush=True);break
 time.sleep(5)

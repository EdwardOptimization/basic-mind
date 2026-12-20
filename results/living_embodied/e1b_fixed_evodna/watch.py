"""Wait without an agent polling the trainer. Only the completed selection starts development."""
import os,time,shutil,subprocess,sys
from pathlib import Path
pid=int(sys.argv[1])
def status():
    print(time.strftime('%H:%M:%S'),Path("results/evolution.csv").read_text().splitlines()[-1],
          'free MB',shutil.disk_usage(".").free//10**6,flush=True)
i=0
while Path(f'/proc/{pid}').exists():
    if i%30==0: status()
    time.sleep(5)
    i+=1
status()
if 'chosen ' not in Path('results/train.log').read_text():
    raise SystemExit('Training ended before selection')
subprocess.run(['bash','post.sh'],check=True)

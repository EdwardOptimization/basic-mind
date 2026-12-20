import time,shutil,sys
from pathlib import Path
target=int(sys.argv[1])
while not Path(f'raw/g{target:03}.npz').exists():
 if 'Traceback' in Path('results/gpu.log').read_text() or shutil.disk_usage('.').free<36*1024*1024:break
 time.sleep(15)
print(Path('results/evolution.csv').read_text().splitlines()[-1])
print(shutil.disk_usage('.'))

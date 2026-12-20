import time
from pathlib import Path
for seed in range(31,36):
    end=f'raw/{seed}_Alien5_B.npz'
    while True:
        log=Path('formal.log').read_text()
        if 'Traceback' in log:raise RuntimeError(log[-900:])
        if end in log:break
        time.sleep(5)
    print(seed,'complete',log.splitlines()[-1],flush=True)

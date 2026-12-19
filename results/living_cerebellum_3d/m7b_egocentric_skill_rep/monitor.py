"""Read-only event monitor. Validate finished shards without touching acquisition."""
import time
from pathlib import Path
from formal_replay import metadata
for seed in range(31,36):
    started=time.monotonic()
    count=0
    for name in ['Snake6','Quad8','Hex12','Alien5']:
        for stage in ('EAB' if name in ('Quad8','Alien5') else 'EA'):
            path=Path(f'raw/{seed}_{name}_{stage}.npz')
            while str(path)+' ' not in Path('formal.log').read_text():
                assert 'Traceback' not in Path('formal.log').read_text()
                time.sleep(3)
            count+=metadata(path)[0]
    print(seed,count,round(time.monotonic()-started),flush=True)

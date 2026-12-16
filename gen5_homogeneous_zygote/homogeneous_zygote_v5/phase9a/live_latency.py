"""Complement the cold-state fan test with a full, active time series."""
import json, subprocess, tempfile
from pathlib import Path
from pin import SRC, OUT, dump
def measure(tmp):
    exe=tmp/'active_full'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fno-math-errno',
                    'load_state.cpp','-o',exe],cwd=SRC,check=True)
    keys='samples nonzero median_ns p95_ns p99_ns checksum'.split()
    result=dict(zip(keys,map(int,subprocess.check_output([exe,OUT/'DNA_B.bin']).split()),strict=True))
    assert result['samples']==2048 and result['nonzero']>1800
    assert 0<result['median_ns']<=result['p95_ns']<1500000
    return result
def verify(tmp):
    old=json.loads((OUT/'live_latency.json').read_text())
    new=measure(tmp)
    assert old['p95_ns']<1500000
    for k in ('samples','nonzero','checksum'):assert old[k]==new[k]
    return new['p95_ns']/1000
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as dirname:
        dump(OUT/'live_latency.json',measure(Path(dirname)),True)

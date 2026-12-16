"""Report descriptive random sign-routing measurements. No test selection or controller access to labels."""
from pathlib import Path
import tempfile,subprocess,csv,io
from pin import OUT,SRC
def measure(work,dna):
    exe=Path(work)/'echo_probe'
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-fno-math-errno','echo_bench.cpp','-o',exe],
                   cwd=SRC,check=True)
    raw=subprocess.check_output([exe,dna])
    data=list(csv.DictReader(io.StringIO(raw.decode())))
    assert len(data)==72 and len({tuple(r[k] for k in ['actuators','plastic','epoch','window']) for r in data})==72
    for r in data:
        q={k:int(v) for k,v in r.items()}
        assert 1<=q['actuators']<=6 and q['sensors']==4*q['actuators']
        assert 0<=q['matched']<=q['pins']-q['zero']
        assert (128 if q['window'] else 16)*81*q['actuators']==q['pins']
        assert abs(q['signed_push'])<=q['absolute_push']
        assert q['absolute_request']==672*q['pins']
    return raw

def repeat(work):
    assert measure(work,OUT/'DNA_B.bin')==(OUT/'echo.csv').read_bytes()

if __name__=='__main__':
    from protocol import authorized
    authorized()
    with tempfile.TemporaryDirectory(prefix='9a-isolated-plexus-') as work:
        raw=measure(work,OUT/'DNA_B.bin')
        with (OUT/'echo.csv').open('xb') as f:f.write(raw)

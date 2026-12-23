import runtime,hashlib
import numpy as np
from pathlib import Path
SHA='cf2a40775481ac5c4e709415aa007f5ff761a581233fb0f82348e8fe89e92b6e'
def anchor():
    x=np.fromfile(runtime.ROOT/'raw/H2D.bin',dtype='<f4')
    assert x.shape==(64,) and hashlib.sha256(x.tobytes()).hexdigest()==SHA
    return x
if __name__=='__main__':
    h=runtime.ROOT.parent/'s2h2_dexhand_balanced_3axis'
    assert any(s.startswith('- D ') and SHA in s for s in (h/'LOCK.md').read_text().splitlines())
    with np.load(h/'raw/champions.npz') as f:x=f['dna'][3]
    assert x.dtype=='<f4' and x.shape==(64,) and hashlib.sha256(x.tobytes()).hexdigest()==SHA
    with open('raw/H2D.bin','xb') as f:f.write(x.tobytes())
    print(SHA)

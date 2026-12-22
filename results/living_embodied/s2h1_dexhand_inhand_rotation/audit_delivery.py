import runtime
import csv,json,hashlib,subprocess,zipfile
from pathlib import Path
import numpy as np
from manifest import files
def audit():
    for f in Path('.').glob('*.sha256'):
        subprocess.run(['sha256sum','--quiet','-c',str(f)],check=True)
    listed={Path(i.split('  ',1)[1]) for i in Path('checksums.sha256').read_text().splitlines()}
    assert listed==set(files())
    assert all(f.stat().st_size<=30_000_000 and not {'home','cache','tmp'}.intersection(f.parts) for f in listed)
    for f in Path('raw').glob('*.npz'):
        with zipfile.ZipFile(f) as z:
            assert all(q.compress_type==zipfile.ZIP_DEFLATED for q in z.infolist())
    with np.load('raw/champions.npz') as p:
        assert p['dna'].shape==(4,64) and p['dna'].dtype==np.float32
        assert all(hashlib.sha256(g.tobytes()).hexdigest() in Path('LOCK.md').read_text() for g in p['dna'])
    for a,ms in [("C",[4,8,32]),("D",[32])]:
        for n in (16,20,24):
            base=np.load(f"raw/blind_{n}_{a}.npz")["sha"][:,:42]
            for m in ms:assert np.array_equal(base,np.load(f"raw/blind_{n}_{a}{m}.npz")["sha"])
    assert len(list(csv.DictReader(open('results/bouts.csv'))))==133568
    assert json.loads(Path('results/verification.json').read_text())['status']=='PASS'
    print('checksums OK',len(listed),'all seals and compressed arrays OK')
if __name__=='__main__':audit()

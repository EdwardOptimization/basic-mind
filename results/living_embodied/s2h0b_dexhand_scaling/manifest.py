import runtime,hashlib
from pathlib import Path
assert Path('results/verification.json').exists() and Path('REPORT.md').exists()
with open('checksums.sha256','w') as f:
    for d in ['.','raw','results','figures']:
        for p in sorted(Path(d).iterdir()):
            if not p.is_file() or p.name=='checksums.sha256':continue
            assert not p.is_symlink()
            if p.stat().st_size>30000000 or p.suffix in {'.ttf','.otf','.ttc'}:continue
            assert p.suffix not in {'.npy','.bin'}
            f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n')

from pathlib import Path
import hashlib
files=[p for p in Path('.').rglob('*') if p.is_file() and not p.is_symlink() and not set(('home','cache','tmp','__pycache__')).intersection(p.parts) and p.suffix not in ('.ttf','.ttc','.otf','.so','.pyc') and p.name!='checksums.sha256']
assert not [p for p in files if p.stat().st_size>30_000_000]
with open('checksums.sha256','w') as f:
    for path in sorted(files):
        print(hashlib.sha256(path.read_bytes()).hexdigest(),str(path),sep='  ',file=f)
print(len(files))

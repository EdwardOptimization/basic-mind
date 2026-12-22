import runtime,hashlib
from pathlib import Path
def files():
    for f in sorted(Path('.').rglob('*')):
        if f.parts[0] in ('home','cache','tmp') or f.name=='checksums.sha256':continue
        if f.is_symlink() or not f.is_file() or f.stat().st_size>30_000_000:continue
        assert f.suffix.lower() not in ['.ttf','.otf','.ttc','.npy','.so','.pyc']
        yield f
if __name__=='__main__':
    with open('checksums.sha256','w') as out:
        for f in files():print(hashlib.sha256(f.read_bytes()).hexdigest(),f,sep='  ',file=out)

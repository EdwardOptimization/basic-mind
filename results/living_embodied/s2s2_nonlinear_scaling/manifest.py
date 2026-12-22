import runtime
import hashlib
from pathlib import Path
def main():
    items=[]
    for folder in [Path('figures'),Path('results'),Path('gate0_before_fslow'),Path('raw')]:
        items.extend(p for p in folder.rglob('*') if p.is_file())
    items.extend(p for p in Path('.').iterdir() if p.is_file() and p.name!='checksums.sha256')
    assert all(not set(p.parts)&{'tmp','home','cache','__pycache__'} and not p.is_symlink() and p.stat().st_size<=30_000_000 and p.suffix.lower() not in ['.ttf','.ttc','.otf'] for p in items)
    assert len(items)==len(set(items))
    with open('checksums.sha256','x') as dest:
        for p in sorted(items):
            dest.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n')
    print(len(items),'files, largest',max(p.stat().st_size for p in items))
if __name__=='__main__':main()

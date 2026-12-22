from pathlib import Path
import subprocess
root=Path('.')
paths=[f for f in root.iterdir() if f.is_file() and f.name!='checksums.sha256']
for folder in ['results','raw','figures']:
    paths.extend(f for f in Path(folder).rglob('*') if f.is_file())
assert all(not p.is_symlink() and p.stat().st_size<=30000000 and p.suffix.lower() not in ('.ttf','.ttc','.otf','.npy') and not set(p.parts)&{'tmp','cache','home'} for p in paths)
with open('checksums.sha256','w') as f:subprocess.run(['sha256sum',*sorted(paths)],stdout=f,check=True)
print(len(paths),'files')

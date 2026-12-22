import runtime,hashlib
from pathlib import Path
files=[]
for folder in ('.','raw','results','figures'):
    for p in Path(folder).iterdir():
        if p.name=='hand24.xml' or p.name=='checksums.sha256' or not p.is_file():continue
        assert p.suffix in {'.sh','.py','.cpp','.hpp','.md','.json','.sha256','.npz','.xml','.png'}
        assert p.stat().st_size<30_000_000 and not p.is_symlink()
        files.append(p)
Path('checksums.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in sorted(files)))

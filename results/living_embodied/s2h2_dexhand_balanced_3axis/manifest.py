import runtime,hashlib,subprocess
from pathlib import Path
files=[]
for d in ['.','raw','figures','results','attempt1','attempt2']:
    for p in Path(d).iterdir():
        if p.is_file() and p.name!='checksums.sha256':
            assert not p.is_symlink() and p.suffix.lower() not in ('.ttf','.otf','.ttc')
            if p.stat().st_size>30_000_000:
                print('size excluded',p);continue
            files.append(p)
with open('checksums.sha256','w') as w:
    for p in sorted(files):
        w.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n')
subprocess.run(['sha256sum','--quiet','-c','checksums.sha256'],check=True)
print(len(files),'files PASS')

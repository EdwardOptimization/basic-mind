from pathlib import Path
import hashlib
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if __name__=='__main__':
    files=[]
    for p in sorted(Path('.').rglob('*')):
        if p.name=='checksums.sha256' or {'cache','tmp','home','__pycache__'}.intersection(p.parts):continue
        if p.is_file() and not p.is_symlink() and p.stat().st_size<=30000000 and p.suffix.lower() not in ('.ttf','.otf','.ttc','.woff','.woff2'):
            files.append(f'{digest(p)}  {p}\n')
    Path('checksums.sha256').write_text(''.join(files))
    print(len(files))

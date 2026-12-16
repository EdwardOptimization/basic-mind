"""One exclusive seal over both trees and the handoff."""
from pin import SRC,ROOT,OUT,DOC,sha
from stat import S_IMODE
MAN=OUT/'SHA256SUMS'
def index():
    files=[];dirs=[]
    for p in (SRC,OUT):
        for x in (p,*p.rglob('*')):
            assert not x.is_symlink()
            assert x.is_dir() or x.is_file()
            assert x.name!='__pycache__'
            (dirs if x.is_dir() else files).append(x)
    assert DOC.is_file() and not DOC.is_symlink()
    return sorted(files+[DOC]),dirs
def manifest(files):
    return ''.join(f'{sha(p)}  {p.relative_to(ROOT)}\n' for p in files if p!=MAN)
def verify():
    files,dirs=index()
    assert all(S_IMODE(p.stat().st_mode)==0o444 for p in files)
    assert all(S_IMODE(p.stat().st_mode)==0o555 for p in dirs)
    assert MAN.read_text()==manifest(files)
    return len(files)-1
if __name__=='__main__':
    from benchmark import verify_frozen,receipt_check
    verify_frozen();receipt_check()
    files,dirs=index()
    with MAN.open('x') as f:f.write(manifest(files))
    for x in files+[MAN]:x.chmod(0o444)
    for x in dirs:x.chmod(0o555)
    print(verify(),'sealed files')

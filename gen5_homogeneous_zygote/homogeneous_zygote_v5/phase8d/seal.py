"""Append-only receipt for the two isolated trees and handoff."""
from pin import SRC,OUT,DOC,ROOT,sha
from protocol import authorized,MARK
import stat
SUMS=OUT/'SHA256SUMS'
def files():
    return sorted([DOC]+[p for f in (SRC,OUT) for p in f.rglob('*') if p.is_file() and p!=SUMS])
def manifest():
    return ''.join(f'{sha(p)}  {p.relative_to(ROOT)}\n' for p in files())
def verify():
    assert SUMS.read_text()==manifest()
    for t in (SRC,OUT):
        for p in [t,*t.rglob('*')]:
            assert not p.is_symlink() and stat.S_IMODE(p.stat().st_mode)==(0o555 if p.is_dir() else 0o444),p
    assert stat.S_IMODE(DOC.stat().st_mode)==0o444 and not DOC.is_symlink()
    return len(files())
def seal():
    authorized()
    assert MARK.is_file() and not SUMS.exists()
    assert (OUT/'upstream.before.json').read_bytes()==(OUT/'upstream.after.json').read_bytes()
    for name in ('replay_audit.json','score/tests.csv','score/graduation.json','engineering.json','overview.svg','score/rewire.csv'):
        assert (OUT/name).is_file()
    for p in files():assert not p.is_symlink() and '__pycache__' not in p.parts
    with SUMS.open('x') as f:f.write(manifest())
    for p in [*files(),SUMS]:p.chmod(0o444)
    for t in (SRC,OUT):
        for p in sorted(t.rglob('*'),reverse=True):
            if p.is_dir():p.chmod(0o555)
        t.chmod(0o555)
    print('SEALED',verify())
if __name__=='__main__':seal()

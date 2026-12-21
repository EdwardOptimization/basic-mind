#!/usr/bin/env python3
import sys
sys.dont_write_bytecode=True
from common import *
import audit

def verify():
    assert __debug__
    check('checksums')
    # Directory size includes the verifier's temporary libraries and caches.
    def bound():
        n=sum(p.stat().st_size for p in Path('.').rglob('*') if p.is_file())
        assert n<30000000,n
        return n
    bound()
    tag='verify'+str(os.getpid())
    try:
        out=audit.audit(tag)
        ref=json.loads((R/'audit.json').read_text())
        for k,v in out.items():
            if k!='replay_max_p99_ms':assert v==ref[k],k
        assert 0<ref['replay_max_p99_ms']<.2
        check('checksums')
        paths={str(p) for p in Path('.').rglob('*') if p.is_file() and 'tmp' not in p.parts and p.name!='checksums.sha256'}
        assert paths=={line.split('  ',1)[1] for line in Path('checksums.sha256').read_text().splitlines()}
        print('PASS native blind replay, atlas, torque, global Holm, hashes, bytes',bound(),'p99_ms',out['replay_max_p99_ms'])
    finally:
        for p in Path('tmp').glob(tag+'*.so'):p.unlink()
if __name__=='__main__':
    try:verify()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)

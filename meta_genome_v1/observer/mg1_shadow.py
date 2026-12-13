"""Read-only recommendations from a separate, mutable observer. Does not drive a body."""
import ctypes as ct
import gzip
import hashlib
import json
from operator import index
from pathlib import Path
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
SAMPLE='proposal greedy exploratory resisted mask child left right born replaced response_a response_b links used pending'.split()
RESULT='matched credited compacted freed edits used'.split()

def number(v,lo,hi):
    x=index(v)
    if not lo<=x<=hi:
        raise ValueError((v,lo,hi))
    return x

def build(folder):
    output=Path(folder).resolve()/'shadow.so'
    if output.exists():
        raise FileExistsError(output)
    subprocess.run(['g++','-std=c++17','-fPIC','-shared','-Wall','-Wextra','-O3',
                    str(HERE/'mg1_shadow.cc'),'-o',str(output)],check=True)
    return output

def bind(library):
    dll=ct.CDLL(str(Path(library).resolve()))
    void=ct.c_void_p
    array=ct.POINTER(ct.c_int32)
    for name,ret,args in (
        ('open',void,[ct.c_char_p,ct.c_size_t]),
        ('sample',ct.c_int,[void,*[ct.c_uint32]*4,array]),
        ('finish',ct.c_int,[void,*[ct.c_int]*4,array]),
        *((key,None,[void]) for key in ('clear','close','gap','discard'))):
        f=getattr(dll,'shadow_'+name);f.argtypes=args;f.restype=ret
    return dll

class Shadow:
    """One instance per body. Use as a context manager. Caller serializes access."""
    def __init__(self,library,weights):
        blob=bytes(weights)
        self._lib=bind(library)
        self._ptr=self._lib.shadow_open(blob,len(blob))
        if not self._ptr:
            raise ValueError('Expected a 200-byte int8 program in [-32, 32] on a little-endian host')
    def _handle(self):
        if not self._ptr:raise RuntimeError('observer closed')
        return self._ptr
    def __enter__(self):
        self._handle()
        return self
    def close(self):
        if self._ptr:
            self._lib.shadow_close(self._ptr)
            self._ptr=None
    def __exit__(self,*unused):self.close()
    def reset(self):self._lib.shadow_clear(self._handle())
    def gap(self):self._lib.shadow_gap(self._handle())
    def discard(self):self._lib.shadow_discard(self._handle())
    def sample(self,readings,coin):
        a,b,c=[number(x,0,2**24-1) for x in readings]
        out=(ct.c_int32*len(SAMPLE))()
        if self._lib.shadow_sample(self._handle(),a,b,c,number(coin,0,2**32-1),out):
            raise RuntimeError('Too many pending proposals or event counter exhausted')
        return dict(zip(SAMPLE,out))
    def finish(self,executed,value):
        actions=[number(x,0,5) for x in executed]
        if len(actions) not in (1,2):raise ValueError('one or two observed actions required')
        out=(ct.c_int32*len(RESULT))()
        if self._lib.shadow_finish(self._handle(),len(actions),actions[0],actions[-1],number(value,-48,24),out):
            raise ValueError('pending action count mismatch')
        return dict(zip(RESULT,out))

def check_fixture(lib,weights,records):
    with Shadow(lib,weights) as o:
        for i,r in enumerate(records):
            packet,coin,d,lag,y,receipt=r
            if i==0:
                a=o.sample(packet,coin)
                miss=o.finish([(a['proposal']+1)%6],-48)
                if miss['matched'] or miss['credited'] or miss['edits']:
                    raise ValueError('off-policy credit')
                o.reset()
            a=o.sample(packet,coin)
            if lag:o.gap()
            b=o.finish([a['proposal']],y)
            if list(a.values())!=d or list(b.values())!=receipt:
                raise ValueError(('witness disagreement',i,a,b))
    return len(records)

def selftest():
    manifest=json.loads((HERE/'manifest.json').read_text())
    for file,digest in manifest['files'].items():
        if hashlib.sha256((HERE/file).read_bytes()).hexdigest()!=digest:raise ValueError(file)
    weights=(HERE/'v1_all.bin').read_bytes()
    if len(weights)!=3200 or weights[:200]!=(HERE/'v1_seed0.bin').read_bytes():
        raise ValueError('sample is not program 0')
    with gzip.open(HERE/'one_contact.json.gz','rt') as f:replay=json.load(f)
    with tempfile.TemporaryDirectory() as folder:
        lib=build(folder)
        total=sum(check_fixture(lib,weights[:200],r) for r in replay)
    print('verified',total,'observations from independent single-contact witnesses')
if __name__=='__main__':selftest()

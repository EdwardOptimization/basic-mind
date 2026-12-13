"""Two passive implementations agree before any proposal is returned. Standard library only."""
import ctypes as C
import gzip,hashlib,json,subprocess,sys,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROPOSAL=('initial banks active bytes upkeep_balance code mask greedy second chosen flags '
          'destination confidence danger meal scar gate refusal new evicted woke switched '
          'parallel after_preview after_move dead expect').split()
ACK='slept credits folded end bytes active pending dead'.split()
def verify():
    expected=json.loads((HERE/'manifest.json').read_text())
    for name,sha in expected['files'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=sha:raise ValueError(name)
def build(path):
    if sys.byteorder!='little':raise RuntimeError('requires little endian')
    dst=(Path(path)/'mg2_observer.so').resolve()
    if dst.exists():raise FileExistsError(dst)
    subprocess.run(['g++','-std=c++17','-O2','-Wall','-Werror','-Wno-unknown-pragmas',
                    '-fPIC','-shared',str(HERE/'obs_api.cc'),'-o',str(dst)],check=True)
    lib=C.CDLL(str(dst));ptr=C.c_void_p;ci=C.c_int
    for name,result,params in [('start_shadow',ptr,[ptr]),('close_shadow',None,[ptr]),('reset_shadow',None,[ptr]),
                               ('propose',ci,[ptr,ptr,ptr]),('respond',ci,[ptr,ci,ci,ci,ptr])]:
        f=getattr(lib,name);f.restype=result;f.argtypes=params
    return lib
def limited(x,lo,hi):
    if type(x)!=int or x<lo or x>hi:raise ValueError('invalid sample or actual record')
    return x
def ensure(rc):
    if rc<=-10:raise RuntimeError('internal disagreement; discard observer',rc)
    if rc:raise ValueError({-1:'no valid transition',-2:'receipt pending',-3:'past 65535 contacts',
        -4:'sample too wide',-5:'executed action differs; reset on divergence',
        -6:'second action needs payment',-7:'range error'}[rc])
class Shadow:
    def __init__(self,library,gene):
        if not isinstance(gene,bytes) or len(gene)!=304 or any(abs(v-256 if v>=128 else v)>48 for v in gene):
            raise ValueError('expected 304 signed weights within [-48,48]')
        self.lib=library;self._ptr=library.start_shadow(C.c_char_p(gene))
        if not self._ptr:raise MemoryError()
    @property
    def ptr(self):
        if self._ptr is None:raise RuntimeError('observer closed')
        return self._ptr
    def reset(self):self.lib.reset_shadow(self.ptr)
    def close(self):
        if self._ptr is not None:self.lib.close_shadow(self._ptr);self._ptr=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def sample(self,triple,tie):
        if len(triple)!=3:raise ValueError('three readings required')
        data=(C.c_uint32*4)(*(limited(i,0,2**24-1) for i in triple),limited(tie,0,2**32-1))
        result=(C.c_int*len(PROPOSAL))()
        ensure(self.lib.propose(self.ptr,data,result))
        return dict(zip(PROPOSAL,result))
    def finish(self,executed,value):
        command=limited(executed,0,5)
        y=0 if value is None else limited(value,-192,40)
        a=(C.c_int*len(ACK))()
        ensure(self.lib.respond(self.ptr,command,y,int(value is not None),a))
        return dict(zip(ACK,a))
def expect_error(fn,*args):
    try:fn(*args)
    except ValueError:return
    raise AssertionError('bad input accepted')
def replay(lib):
    genes=(HERE/'v2_all.bin').read_bytes()
    assert len(genes)==16*304 and genes[:304]==(HERE/'v2_seed0.bin').read_bytes()
    with gzip.open(HERE/'samples.json.gz','rt') as f:records=json.load(f)
    total=0
    for i,episodes in enumerate(records):
        with Shadow(lib,genes[i*304:(i+1)*304]) as s:
            for sequence in episodes:
                s.reset()
                for triple,coin,expected,outcome,receipt in sequence:
                    proposal=s.sample(triple,coin)
                    assert list(proposal.values())==expected,(i,total,proposal,expected)
                    total+=1
                    if proposal['dead']:
                        assert receipt is None
                        break
                    cmd=proposal['expect']
                    if receipt[1]==1:expect_error(s.finish,(cmd+1)%6,outcome)
                    assert list(s.finish(cmd,outcome).values())==receipt
    assert len(records)==16 and all(len(x)==6 for x in records)
    with Shadow(lib,genes[:304]) as s:
        expect_error(s.sample,[0,0,2**24],3)
        expect_error(s.finish,1,2)
        x=s.sample([1,1,1],123)
        expect_error(s.sample,[1,1,1],123)
        a=s.finish(x['expect'],None);assert a['pending']==1
        y=s.sample([2,2,2],456)
        expect_error(s.finish,y['expect'],None)
        a=s.finish(y['expect'],0);assert a['credits']==2 and not a['pending']
        s.reset();assert s.sample([1,1,1],123)==x
        for tick in range(3):
            p=x if tick==0 else s.sample([1,1,1],123)
            a=s.finish(p['expect'],-192)
        assert a['dead']==4 and not a['credits']
        expect_error(s.sample,[0,0,0],0)
    print('PASS replay, reset, mismatch, omission, zero and death',total,'ticks',len(records),'seeds')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    verify()
    with tempfile.TemporaryDirectory() as tmp:replay(build(tmp))

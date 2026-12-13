"""Public ABI for D122, generation and verification of contact schedules.
The controller language has no field arguments; all accesses are in the driver."""
from forge import *
import ctypes
from functools import lru_cache
PANELS=('single','triple','novel','easy')
LENGTHS=(640,1408,640,640)
NAMES=('v2','tuned','blank','sham','v1','D118','fixed','repeat','fixed24',
       'no_plan','no_branch','blind','bill','no_fuel','no_share','comfort','comfort_fixed')
ROWS=(17,15,15,15)
CANDIDATE=(0,6,5,4,-1,-1,1,2,3,0,0,0,0,0,0,0,0)
STEP=64
NO=8192
SEEDS=16
PER=512
SNAP=968
def mix32(x):
    x=int(x)&4294967295
    x=(x^(x>>16))*0x7feb352d&4294967295
    x=(x^(x>>15))*0x846ca68b&4294967295
    return x^(x>>16)
def draw(k,p,c):
    return mix32(int(k)+2654435769*int(p)+1821285621*int(c))
def register(panel,start,n):
    rows=[];switches=[]
    for j in range(start,start+n):
        r=(j*2654435761+0x640db9d7)%2**32
        edge=[192*l+draw(r,l,405)%32 for l in range(1,7)]
        noise=[0,0,5,4][draw(r,0,400)%4] if panel!=3 else 0
        lost=draw(r,0,401)%2 if panel!=3 else 0
        rows.append((r,panel,LENGTHS[panel],noise,lost,0,draw(r,0,402),edge[0]))
        switches.append(edge)
    return np.array(rows,np.uint32),np.array(switches,np.int32)
def mapping():
    order=np.zeros((17,3),np.int32)
    order[4,0]=1;order[5,0]=2
    order[9:15,1]=np.arange(1,7)
    order[15:,2]=1;order[16,1]=2
    return order
def assemble(genes,v1):
    assert genes.shape==(16,7,304) and v1.shape==(16,200)
    output=np.zeros((16,17,304),'i1')
    for j,k in enumerate(CANDIDATE):
        if k<0:output[:,j,:200]=v1
        else:output[:,j]=genes[:,k]
    return output
@lru_cache(None)
def interface(so):
    entry=ctypes.CDLL(str(Path(so).resolve())).relay
    p=ctypes.c_void_p;i=ctypes.c_int
    entry.argtypes=[p,p,p,i,i,i,p,p,p]
    entry.restype=i
    return entry
def run(lib,genes,plan,w):
    m=len(genes);n=len(w)
    assert w.shape==(n,8) and w.dtype==np.uint32 and n%32==0
    ticks=int(w[0,2])*4;assert (w[:,2]*4==ticks).all() and 0<ticks<=5632
    assert genes.shape==(m,304) and genes.dtype==np.int8 and plan.shape==(m,3) and plan.dtype==np.int32
    assert all(x.flags.c_contiguous for x in (genes,plan,w))
    a=np.zeros((m,n,COLS),np.int32);t=np.zeros((m,n,ticks,WORDS),np.uint32)
    s=np.zeros((m,n,SNAP),np.uint8)
    start=time.perf_counter()
    code=interface(lib)(genes.ctypes.data,plan.ctypes.data,w.ctypes.data,m,n,ticks,
                        a.ctypes.data,t.ctypes.data,s.ctypes.data)
    elapsed=time.perf_counter()-start
    if code:raise RuntimeError('relay',code)
    balance(a)
    return (a,t,s),elapsed
_memcmp=ct.CDLL(None).memcmp
_memcmp.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t]
_memcmp.restype=ct.c_int
def same(x,y,why):
    assert x.shape==y.shape and x.dtype==y.dtype and x.flags.c_contiguous and y.flags.c_contiguous
    if _memcmp(x.ctypes.data,y.ctypes.data,x.nbytes):
        a,b=x.ravel(),y.ravel()
        for start in range(0,len(a),1<<20):
            sub=slice(start,start+(1<<20))
            diff=np.flatnonzero(a[sub]!=b[sub])
            if len(diff):
                k=start+int(diff[0])
                raise AssertionError((why,np.unravel_index(k,x.shape),int(a[k]),int(b[k])))
        raise RuntimeError(why)
def compare(one,two,why):
    for k in (1,0,2):same(one[k],two[k],(why,k))
def prefixes(data,plan,w):
    a,t,s=data
    m,n=t.shape[:2]
    assert not s[4:6].any()
    assert np.all(s[:,:,:4].view('u4')<=1)
    at=w[:,7]*4
    expect=a[:,:,2]>at[None]
    expect[4:6]=False
    eq(expect,s[:,:,0])
    assert not s[~expect].any()
    m0=s[0]
    assert np.all(s[9:]==m0)
    for j in range(n):
        end=int(at[j])
        if expect[0,j]:
            assert int(t[0,j,end,5])==int(m0[j,952:956].copy().view('<u4')[0])
            assert int(m0[j,56:60].copy().view('<u4')[0])==end
        else:
            assert not a[0,j,1] and a[0,j,26]>0
        for k in range(9,m):
            same(t[0,j,:end],t[k,j,:end],('prefix',k,j))
            if not expect[0,j]:
                same(a[0,j],a[k,j],('death',k,j))
                assert not t[k,j,end:].any()
            if expect[0,j]:
                same(t[0,j,end,:8],t[k,j,end,:8],('split input',k,j))
            future=t[k,j,end:]
            if plan[k,1] in (1,4):
                assert not (future[:,12]>>(24 if plan[k,1]==1 else 25)).any()
            if plan[k,1]==2:
                assert not (future[:,20]>>16).any()
                assert not ((future[:,23]>>8)&255).any()
                assert not (future[:,28]&255).any()
            if plan[k,1]==6:assert not (future[:,23]>>24).any()
            if plan[k,2]:assert not (future[:,17]>>31).any()
    return int(expect[0].sum())


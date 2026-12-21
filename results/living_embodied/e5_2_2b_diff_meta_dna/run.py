import ctypes as ct, csv, sys, time, hashlib, subprocess
from pathlib import Path
import numpy as np
from functools import lru_cache
anchor='../e3_scale500k_multimorph/raw/evo_dna_500k.npz'
names=['2B-ZeroShot','2B-Calibrated','Random-2B-Calibrated','E3','Explore-Frozen','Frozen-Base']
tests=['front','rear','gain','crawler']
src=['raw/MetaEvoDNA-2B.npz','raw/2B-Calibrated.npz','raw/Random-2B-Calibrated.npz',anchor,anchor,anchor]
modes=[1,1,1,0,2,3]
header='test,seed,arm,gain,mask,start,branch,sum_v,caps,low,sublow,active,writes,diff,silent,last_ms,torque,checks,w_l1,clock'
times='test,seed,arm,gain,n,n_active,all_p99_ms,active_p99_ms'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weather(first,count,n,T):
    D=n*3+14
    wx=np.empty((count,T,D+3))
    goals=np.empty((count,2048,2))
    z=np.empty((count,T,n,18),'f')
    for i,s in enumerate(range(first,first+count)):
        gen=np.random.default_rng(20000+s)
        for j,k in ((0,16500),(16500,T)):
            wx[i,j:k,:D]=gen.normal(size=(k-j,D))*.0005
            wx[i,j:k,D:]=gen.normal(size=(k-j,3))*.2
        wx[i,1500:3000]*=10
        a,l=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
        goals[i]=np.column_stack((l*np.cos(a),l*np.sin(a)))
        z[i]=np.random.default_rng(50000+s).standard_normal((T,n,18),dtype=np.float32)
    return wx,goals,z
header+=',first_ms,fall_ms'
@lru_cache(None)
def lib(n):
    a=ct.CDLL('./stage.so')
    assert getattr(a,'init'+str(n))()==0
    return a
def checks(*paths):
    subprocess.run(['sha256sum','--quiet','-c',*(s+'.sha256' for s in paths)],check=True)
def freeze(path,files):
    with open(path+'.sha256','x') as f:
        for p in files:print(sha(p),p,sep='  ',file=f)
def evaluate(arm,k,first=3201,num=24,source=None):
    assert (first,num) in [(3201,24),(3201,1),(1001,1)]
    n=6 if k==3 else 8
    idx=names.index(arm) if arm in names else 1
    gene=np.load(source or src[idx])['dna'].astype('d')
    assert len(gene)==(662 if modes[idx]==1 else 52)
    f=getattr(lib(n),'batch'+str(n));f.argtypes=[ct.c_char_p]+[ct.c_int]*4+[ct.c_void_p]*4
    args=(gene,*weather(first,num,n,16500))
    file=Path('tmp/batch.csv')
    assert f(bytes(file),first,num,k,modes[idx],*(v.ctypes.data for v in args))==28
    rows=[];tm=[]
    for r in file.read_text().splitlines():
        t=r.startswith('@')
        v=(r[2:] if t else r).split(',')
        v[2]=arm
        (tm if t else rows).append(','.join(v))
    file.unlink()
    return rows,tm
def suite(tag,arms,first=3201,num=24):
    acc=[];tim=[]
    for arm,source in arms:
        for k in range(4):
            print(time.ctime(),tag,arm,tests[k],flush=True)
            a,b=evaluate(arm,k,first,num,source)
            acc.extend(a);tim.extend(b)
    for key,h,rr in [(tag,header,acc),(tag+'_timing',times,tim)]:
        with open('results/'+key+'.csv','x') as f:f.write(h+'\n'+'\n'.join(rr)+'\n')
    if tag=='bench':
        assert all(float(v.split(',')[-1])<.2 for v in tim)
        assert all(any(v.split(',')[2]==a and int(v.split(',')[5])>0 for v in tim) for a,s in arms)
        print('native p99',tim,flush=True)
if __name__=='__main__':
    checks('inputs','initial','world','meta','deploy')
    if sys.argv[1]=='bench':
        suite('bench',[('2B-ZeroShot',src[0]),('Random-2B','raw/Random-2B.npz')],1001,1)
    if sys.argv[1]=='zero':
        checks('qualified')
        suite('zero',[(names[0],src[0])])
    if sys.argv[1]=='validation':
        checks('qualified','frozen')
        suite('validation',list(zip(names[1:],src[1:])))

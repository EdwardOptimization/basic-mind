import ctypes as ct, csv, sys, time, hashlib, subprocess
from pathlib import Path
import numpy as np
from functools import lru_cache

tests=['aba','front','rear','gain','crawler']
arms=['E3','E1c','Explore-Frozen','Frozen-Base']
header='test,seed,arm,gain,mask,start,branch,sum_v,caps,low,sublow,active,writes,diff,silent,last_ms,torque,checks,w_l1,clock'
times='test,seed,arm,gain,n,n_active,all_p99_ms,active_p99_ms'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def genes():
    a=np.zeros((4,52))
    for i,file in enumerate(['../e3_scale500k_multimorph/raw/evo_dna_500k.npz','../e1c_warp_aligned/raw/evo_dna_warp_aligned.npz']):
        d=np.load(file)['dna']
        assert d.shape==(52,) and d.dtype=='<f4' and d.nbytes==208 and np.isfinite(d).all()
        a[i]=d
    a[2]=a[0]
    return a
@lru_cache(2)
def lib(n):
    m=ct.CDLL(f'./stage{n}.so')
    assert m.init()==0
    m.batch.argtypes=[ct.c_char_p]+[ct.c_int]*6+[ct.c_void_p]*4
    return m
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
def batch(test,gain=0,count=32,cal=False,nofork=False,tmp='.batch'):
    n=6 if test=='crawler' else 8
    first=3001 if cal else 3101
    assert (cal and test=='gain' and count==8) or (not cal and count in (1,32))
    gene=np.zeros((4,52)) if cal else genes()
    args=(gene,*weather(first,count,n,25500 if test=='aba' else 16500))
    assert lib(n).batch(tmp.encode(),first,count,tests.index(test),gain,cal,nofork,*(a.ctypes.data for a in args))==28
    lines=Path(tmp).read_text().splitlines()
    Path(tmp).unlink()
    return [r for r in lines if not r.startswith('@')],[r[2:] for r in lines if r.startswith('@')]
def save(name,h,rows):
    Path(f'results/{name}.csv').write_text(h+'\n'+'\n'.join(rows)+'\n')
def calibration():
    assert not Path('results/calibration.csv').exists()
    subprocess.run(['sha256sum','-c','initial.sha256'],check=True)
    raw,timing=batch('gain',count=8,cal=True)
    save('calibration',header,raw)
    save('calibration_timing',times,timing)
    rows=list(csv.DictReader([header]+raw))
    eligible=[]
    for k in [1,2,3]:
        r=[x for x in rows if int(x['gain'])==k and x['branch']=='live']
        falls=len({x['seed'] for x in r if float(x['low'])<=0})
        h,v=[np.mean([float(x['sum_v'])/1.5 for x in r if lo<=int(x['start'])<hi]) for lo,hi in [(0,30),(60,300)]]
        print(k,falls,h,v,1-v/h)
        if falls<=2 and 30<=v<=200 and v<=h/2: eligible.append(k)
    print('eligible',eligible)
if __name__=='__main__':
    if sys.argv[1]=='cal':calibration()
    elif sys.argv[1]=='main':
        subprocess.run(['sha256sum','-c','locked.sha256'],check=True)
        subprocess.run(['sha256sum','-c','inputs.sha256'],check=True)
        val=int(Path('selected').read_text())
        for test in tests:
            if test=='gain' and val==0:continue
            print(time.ctime(),test,flush=True)
            a,b=batch(test,val if test=='gain' else 0)
            save(test,header,a)
            save(test+'_timing',times,b)
            print(time.ctime(),len(a),len(b),flush=True)

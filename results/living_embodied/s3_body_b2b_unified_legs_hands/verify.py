"""Standalone verification. No access to other experiment directories."""
import sys,os,subprocess
from pathlib import Path
if not __debug__:raise RuntimeError('assertions required')
sys.dont_write_bytecode=True
os.chdir(Path(__file__).resolve().parent)
cache=Path.cwd()/'.cache'
cache.mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(cache),HOME=str(cache),XDG_CACHE_HOME=str(cache),WARP_CACHE_PATH=str(cache/'warp'),
                  CUDA_CACHE_PATH=str(cache/'cuda'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='1')
for lock in ['pre','initial','resume','repair','champion','freeze','release','exam','archive']:
 subprocess.run(['sha256sum','-c','--quiet',lock+'.sha256'],check=True)
subprocess.run(['bash','final_build.sh'],check=True)
from audit import *
from selection import *
from exam import blind,release
from stats import tests,summary
from sealed import bodies
import csv
def check_stats():
 from scipy.stats import rankdata
 rows=list(csv.DictReader(open('results/paired_holm.csv')))
 assert len(rows)==19
 prev=0
 for j,r in enumerate(sorted(rows,key=lambda a:float(a['p_exact']))):
    b=r['body'];z=unpack('raw/exam_'+b+'.npz');key=r['endpoint']
    if key=='DiD':
        v=(z['plastic'][...,4]-z['plastic'][...,3])-(z['noheal'][...,4]-z['noheal'][...,3])
    else:v=z['heavy' if key=='heavy' else 'intact'][...,5 if key=='K14' else 0]
    x=(v[3:]-v[:3]).mean(0);assert float(r['mean_B_minus_A'])==x.mean()
    x=x[x!=0]
    ranks=(2*rankdata(abs(x))).astype(int)
    w=min(ranks[x>0].sum(),ranks[x<0].sum())
    poly=np.ones(1,dtype='int64')
    for t in ranks:poly=np.pad(poly,(0,t))+np.pad(poly,(t,0))
    exact=min(1.,float(poly[:w+1].sum())*2/2**len(x))
    prev=max(prev,min(1.,(19-j)*exact))
    assert (float(r['p_exact']),float(r['p_Holm']),int(r['reject']),float(r['W']))==(exact,prev,int(prev<=.05),w/2)
 assert tests(bodies)==Path('results/paired_holm.csv').read_text()
 assert summary(bodies)==Path('results/summary.csv').read_text()
def verify():
 size=sum(f.stat().st_size for f in Path('raw').rglob('*') if f.is_file())
 assert size<15000000
 print('SHA locks, C++17 rebuild PASS. raw bytes',size)
 engineering()
 q=unpack('raw/retest.npz');xs=[]
 for name,n in train.items():
    for k in ['2','7']:
        z=q[name+k];safe(z,n,2)
        assert (z[:,2]==1).all() and abs(z[:,[0,5]]).max()<.01
    x=q[name].astype(float);safe(x,n,4608);xs.append(x.reshape(2,3,384,2,32))
 assert (domains(np.stack(xs)).mean(2)>0).any(-1).all()
 pool=updates()
 assert pool.tobytes()==reconstruct().tobytes()
 print('450 independent PGPE-ClipUp updates PASS')
 d,w,f=select(pool,True)
 assert d.tobytes()==champions().tobytes()
 assert post(d)==json.loads(Path('results/post.json').read_text())
 release()
 print('2304 native selection trajectories, champions and locked parity PASS')
 blind(True)
 count=0;torque=0
 for name,n in bodies.items():
    z=unpack('raw/exam_'+name+'.npz')
    count+=sum(x.shape[0]*x.shape[1] for k,x in z.items() if k.endswith('_hash'))
    torque+=sum(int(z[k][...,29].sum()) for k in ['cut','plastic','noheal'])
    x=z['intact'];axes=x[...,10:16].reshape(6,-1,3,2).mean(-1)
    np.testing.assert_allclose((axes.mean(-1)+np.cbrt(axes.clip(0).prod(-1)))/2,x[...,0],atol=1e-14,rtol=0)
    np.testing.assert_allclose(x[...,10:24 if n>=16 else 16].mean(-1),x[...,5],atol=1e-14,rtol=0)
    strict=(x[...,10:24 if n>=16 else 16]>0).all(-1)&(x[...,7]==1)&(x[...,1]<.05)
    assert np.array_equal(strict,x[...,4])
    np.testing.assert_allclose(x[...,0],z['plastic'][...,0],atol=1e-14,rtol=0)
 print(count,'blind trajectories bit-exact,',torque,'blind severed substep-channel assertions PASS')
 check_stats()
 print('19 paired exact tests and global Holm PASS')
 print('VERIFY PASS')
if __name__=='__main__':verify()

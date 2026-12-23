"""Standalone verification. No access to other experiment directories."""
import sys,os,subprocess
from pathlib import Path
if not __debug__:raise RuntimeError('assertions required')
sys.dont_write_bytecode=True
os.chdir(Path(__file__).resolve().parent)
if not os.environ.get("B3B_VERIFY"):
 os.execvp("bash",["bash","-ec",'mkdir -p .cache; source env.sh; export B3B_VERIFY=1; exec "$P" -uB verify.py'])
cache=Path.cwd()/'.cache'
cache.mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(cache),HOME=str(cache),XDG_CACHE_HOME=str(cache),WARP_CACHE_PATH=str(cache/'warp'),
                  CUDA_CACHE_PATH=str(cache/'cuda'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='1')
for lock in ['initial','champion','freeze','release','exam','archive']:
 subprocess.run(['sha256sum','-c','--quiet',lock+'.sha256'],check=True)
for args in [['build.sh'],['build.sh','gpu'],['build_exam.sh']]:
 subprocess.run(['bash',*args],check=True)
import trajectory,fixtures
from audit import *
from selection import *
from exam import blind,release
from stats import tests,summary
from sealed import bodies
import csv
def check_stats():
 from scipy.stats import rankdata
 rows=list(csv.DictReader(open('results/paired_holm.csv')))
 assert len(rows)==19 and len({(r['body'],r['endpoint']) for r in rows})==19
 prev=0
 for j,r in enumerate(sorted(rows,key=lambda a:float(a['p_exact']))):
    b=r['body'];z=unpack('raw/exam_'+b+'.npz');key=r['endpoint']
    if key=='DiD':
        v=(z['plastic'][...,4]-z['plastic'][...,3])-(z['noheal'][...,4]-z['noheal'][...,3])
    else:v=z['heavy' if key=='heavy' else 'intact'][...,5 if key=='K14' else 0]
    x=(v[3:]-v[:3]).mean(0);assert float(r['mean_B_minus_A'])==x.mean()
    assert float(r['median_B_minus_A'])==np.median(x) and int(r['worlds'])==len(x)
    x=x[x!=0]
    assert int(r['nonzero'])==len(x)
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
 fixtures.make(True)
 trajectory.write(True)
 assert sha('raw/phi.bin')=='d9a1a4d99d5eb851e2f5d5bbf0267af5efa01bc4a7f8c1b263443454691acf1c'
 assert sha('pgpe.py')=='eaf8d012362e8e148a078aa3c0a03e707494991d1e6a352730bdcc6bbb099060'
 assert len(list(Path('raw').glob('g*.npz')))==100
 assert gate()['minutes']<=65 and gate()['pop']==384
 pool=updates()
 assert pool.tobytes()==reconstruct().tobytes()
 print('600 independent PGPE-ClipUp updates PASS')
 d,w,f=select(pool,True)
 assert d.tobytes()==champions().tobytes()
 for i,name in enumerate(names):
    assert f'* {name} {labels[w[i]]} {f[i,w[i]]} {sha("raw/"+name+".bin")}' in Path('LOCK.md').read_text()
    assert Path('raw/'+name+'.bin').stat().st_size==304
 assert post(d)==json.loads(Path('results/post.json').read_text())
 release()
 print('2304 native selection trajectories, champions and locked parity PASS')
 import mujoco
 from sealed import directions
 assert directions.shape==(8,3) and len(np.unique(np.sign(directions),axis=0))==8
 assert np.allclose(abs(directions),1/np.sqrt(3))
 for b,n in bodies.items():
    m=mujoco.MjModel.from_xml_path(f'raw/{b}.xml')
    assert m.nu==n and m.opt.cone==1
    if n>=16:assert abs(m.body_mass[1]-(.09 if b in ('Sphere24','UnseenBlock24') else .06))<1e-12
 blind(True)
 count=0;torque=0
 for name,n in bodies.items():
    z=unpack('raw/exam_'+name+'.npz')
    count+=sum(x.shape[0]*x.shape[1] for k,x in z.items() if k.endswith('_hash'))
    torque+=sum(int(z[k][...,29].sum()) for k in ['cut','plastic','noheal'])
    assert np.array_equal(z['double'][...,0:24],z['intact'][3:,...,0:24])
    assert not z['noplastic'][...,9].any()
    assert np.all(z['plastic'][...,29]==(24000 if n>=16 else 12000))
    x=z['intact'];axes=x[...,10:16].reshape(6,-1,3,2).mean(-1)
    np.testing.assert_allclose(.25*axes.mean(-1)+.75*np.cbrt(axes.clip(0).prod(-1)),x[...,0],atol=1e-14,rtol=0)
    np.testing.assert_allclose(x[...,10:24 if n>=16 else 16].mean(-1),x[...,5],atol=1e-14,rtol=0)
    strict=(x[...,10:24 if n>=16 else 16]>0).all(-1)&(x[...,7]==1)&(x[...,1]<.05)
    assert np.array_equal(strict,x[...,4])
    np.testing.assert_allclose(x[...,0],z['plastic'][...,0],atol=1e-14,rtol=0)
 assert count==6912 and torque==46080000
 print(count,'blind trajectories bit-exact,',torque,'blind severed substep-channel assertions PASS')
 check_stats()
 print('19 paired exact tests and global Holm PASS')
 print('VERIFY PASS')
if __name__=='__main__':verify()

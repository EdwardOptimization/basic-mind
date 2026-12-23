"""Rebuild and audit the STOP archive. Exit 2 means mandatory science gates failed."""
import os,sys,subprocess
from pathlib import Path
sys.dont_write_bytecode=True
os.chdir(Path(__file__).resolve().parent)
root=Path.cwd()
cache=root/'.cache'
cache.mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(cache),HOME=str(cache),XDG_CACHE_HOME=str(cache),WARP_CACHE_PATH=str(cache/'warp'),
                  CUDA_CACHE_PATH=str(cache/'cuda'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='1')
assert __debug__
for manifest in ['initial','fixture','original','amendment','gate_lock']:
    subprocess.run(['sha256sum','-c','--quiet',manifest+'.sha256'],check=True)
for target in ['native','gpu']:subprocess.run(['bash','build.sh',target],check=True)
from evaluate_gate import *
import native_gate,independent
from gpu_gate import fixtures
assert not Path('champion.sha256').exists() and not Path('LOCK.md').exists()
assert sum(f.stat().st_size for f in Path('raw').rglob('*') if f.is_file())<15000000
s=json.loads(Path('results/gate.json').read_text())
assert s==adjudicate()
native_gate.run(replay=True)
print('Native Gate 0 bitwise replay PASS (272 full runs and 2 fixture captures)')
assert fixtures()==s['parity']
d=samples()
assert np.array_equal(d[:,40:],np.stack([.28*np.random.default_rng(777).standard_normal((96,32))]*2,axis=1).__mul__(np.array([1,-1])[None,:,None]).reshape(192,32).astype('f'))
ks=[];checks=0;errors=[];bad=[]
for body,n in train.items():
    r=unpack(f'raw/{body}_native.npz')
    if 'a' in r:
        for arm in (0,1):
            for dna in d[:3]:
                u=independent.replay(dna,arm,r['a'],r['y'])
                v=native_gate.fixture(dna,arm,r['a'],r['y'])
                errors.append(np.max(abs(u-v)))
    obs=r['obs8'].astype(float).reshape(32,600,6)
    corr=np.array([np.corrcoef(x[:,:3].ravel(),x[:,3:].ravel())[0,1] for x in obs])
    np.testing.assert_allclose(corr,r['m8'][...,16].ravel(),atol=1e-7,rtol=0)
    if np.median(corr)<=.25:bad.append(body+'_forward')
    assert np.array_equal(r['jump8'][...,:51],r['jump6'][...,:51])
    pre=r['jump8'][...,:50].mean(-1)
    post=r['jump8'][...,51:].mean(-1)
    delta=post-r['jump6'][...,51:].mean(-1)
    np.testing.assert_allclose(np.median(delta),s['bodies'][body]['paired'],atol=1e-13,rtol=0)
    if np.median(delta)<=0 or (delta>0).sum()<=16 or np.median(post)<=np.median(pre):bad.append(body+'_surprise')
    for side in (8101,8102):
        packet=schedule(side,n,True)
        assert np.all(packet[-1600:-1400,:3]==packet[-1500,:3])
    zero=unpack(f'raw/{body}_zero.npz')
    gpu=unpack(f'raw/{body}_batch192.npz')['x'].astype(float)
    for block in [gpu,r['m2'],r['m7'],r['m8'],zero['m2'],zero['m7']]:
        assert np.all(block[...,29]==6000*(2 if n<16 else 4))
        checks+=int(block[...,29].sum())
        assert not block[...,[28,30]].any() and np.isfinite(block).all()
        if block.size<=64:assert np.all(block[...,2]==1) and np.max(abs(block[...,0]))<.01
    axes=gpu[:,10:16].reshape(-1,3,2).mean(-1)
    k=.5*(axes.mean(-1)+np.cbrt(axes.clip(0).prod(-1)))
    np.testing.assert_allclose(k,gpu[:,0],atol=2e-7,rtol=0)
    ks.append(k.reshape(2,3,192,2).mean((1,3)))
assert checks==sum(t['torque_checks'] for t in s['bodies'].values())
joint=((ks[0]+ks[1]>.04)&(ks[2]+ks[3]>.04)).sum(-1)
assert joint.tolist()==s['samples']['joint_mean']
if not joint.all():bad.append('joint')
assert sorted(bad)==sorted(s['failed'])
assert max(errors)<1e-10
print('NumPy vs C++ max |du|',max(errors))
print('Cut substep-channel checks',checks,'all zero. Gate-only audit PASS')
print('GATE_0_STOP',bad,'0 updates, no selection or blind exam. Full verification unavailable.')
sys.exit(2)

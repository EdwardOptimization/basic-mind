"""Standalone verifier. Run from this directory with the specified environment."""
import os,sys,subprocess
from pathlib import Path
if os.environ.get('B')!=str(Path(__file__).resolve().parent) or os.environ.get('B1_VERIFIER')!='1':
 os.chdir(Path(__file__).resolve().parent)
 os.execvp('bash',['bash','-ec','source env.sh; export B1_VERIFIER=1; exec "$PY" -B -u verify.py'])
assert __debug__
for f in ['initial','champion','freeze','clearance','models','exam']:
 subprocess.run(['sha256sum','-c','--quiet',f+'.sha256'],check=True)
for target in ['native','gpu']:subprocess.run(['bash','build.sh',target],check=True)
from analysis import *
from independent import optimizer,signed
from sanity import samples,fixture_data
from gate import audit
from hand import hand_trials
def verify_gate():
 audit()
 g=json.loads(Path('results/gate.json').read_text())
 for body,n in zip(train,[8,6]):
    data=np.load('raw/'+body+'_gate.npz')
    for k in 'AB':
        x=data[k].astype(float)
        assert x.shape==(384,4,32) and (x[:,:,29]==12000).all() and not x[:,:,28].any() and not x[:,:,30].any()
        assert x[:,:,0].mean(1).max()==g[body][k]['max_K']>.05
    for key in ['zero','native2','native7']:
        x=data[key]
        assert (x[...,2]==1).all() and abs(x[...,0]).max()<.01 and not x[...,28].any() and not x[...,30].any()
    d=samples()
    for mode in [2,7,0,6]:
        m=1 if mode in (2,7) else 64
        x,h=native(body,n,d[:m],[int(m>1)]*m,range(8101,8105),mode)
        same(data[('native' if m==1 else 'mirror')+str(mode)],x)
        same(data[('hash' if m==1 else 'digest')+str(mode)],h)
    z=data['mirror0']
    assert np.median(z[:,:,16:18],axis=(0,1)).min()>.05 and z[:,:,18:20].min()>0
    assert np.median(z[:,:,21])>np.median(z[:,:,20]) and np.median(z[:,:,21]-data['mirror6'][:,:,21])>0
    a,y=fixture_data(body,n)
    fixture_file=np.load('raw/'+body+'_fixture.npz')
    same(a,fixture_file['a']);same(y,fixture_file['y'])
    for k,v in check(np.tile(d[:3],(2,1)),[0]*3+[1]*3,a,y).items():assert v==g[body][k]
 assert 40<=g['projected_minutes']<=65
 print('gate, fixtures and invariants PASS')
def verify_selection():
 for name,(a,s) in zip(names,lines):
    optimizer(s,np.load('raw/'+name+'_train.npz'),phi)
 replay()
 print('450 independent PGPE-ClipUp updates PASS')
 d,arms=candidates()
 sel=np.load('raw/selection.npz')
 for i,(body,n) in enumerate(zip(train,[8,6])):
    same(parity(d,arms,body),sel['err'][i])
    x,h=native(body,n,d,arms,range(600001,600013))
    same(x,sel['x'][i]);same(h,sel['h'][i])
 winners,_,_=rank(sel['x'],sel['err'])
 champs,arms=clearance()
 same(d[14*np.arange(6)+winners],champs)
 post=json.loads(Path('results/postfreeze.json').read_text())
 for body in train:assert parity(champs,arms,body,True)==post[body]
 print('2016 native selection trajectories, hashes, champions and parity PASS')
 return champs,arms
def verify_exam(d,arms):
 total=0
 for path,x,h in trials(d,arms):
    record=np.load(path)
    same(record['x'],x);same(record['h'],h)
    total+=x.shape[0]*x.shape[1]
 for path,x,h in hand_trials(d,arms):
    record=np.load(path)
    same(record['x'],x);same(record['h'],h)
    total+=x.shape[0]*x.shape[1]
 print(total,'blind trajectories PASS')
def verify_stats():
 import analysis
 def cross(v):
    p=exact(v)
    assert signed(v)==p[1]
    return p
 analysis.exact=cross
 for path,s in tables().items():assert Path(path).read_bytes()==s.encode()
 rows=list(csv.DictReader(open('results/paired_holm.csv')))
 for r in rows:
    pv=float(r['p'])
    assert float(r['holm'])==min(1.,max(float(q['p'])*sum(float(z['p'])>=float(q['p']) for z in rows) for q in rows if float(q['p'])<=pv))
 size=sum(p.stat().st_size for p in Path('raw').rglob('*') if p.is_file())
 assert size<15000000
 print('83 exact Wilcoxon and global Holm PASS, raw bytes',size)
from models import checkmodel
for body in bodies:checkmodel(body)
verify_gate()
verify_exam(*verify_selection())
verify_stats()
print('B1 PASS')

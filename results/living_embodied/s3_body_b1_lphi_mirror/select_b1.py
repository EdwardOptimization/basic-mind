from host import *
import evolve
def locked(path):
 subprocess.run(['sha256sum','--quiet','-c',path],check=True)
def manifest(path,files):
 with open(path,'x') as f:
    for p in files:f.write(sha(p)+'  '+str(p)+'\n')
def same(x,y):
 assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
def replay():
 for name,(a,s) in zip(names,lines):
    store=np.load('raw/'+name+'_train.npz')
    record=evolve.run(a,s,lambda g,d:store['scores'][g-1])
    for key,x in record.items():same(store[key],x)
def candidates():
 dna=np.concatenate([np.load('raw/'+name+'_train.npz')['pool'] for name in names])
 return dna,np.repeat([a for a,s in lines],14)
def parity(d,arms,body,full=False):
 from engine import fixture_gpu
 z=np.load('raw/'+body+'_fixture.npz')
 a,y=z['a'],z['y']
 if full:return check(d,arms,a,y)
 ref=np.stack([fixture(b,i,a,y) for b,i in zip(d,arms)])
 return np.abs(fixture_gpu(d,arms,a,y)-ref).max((1,2))
def rank(x,err):
 score=fitness(x).mean((0,2)).reshape(6,14)
 valid=(err.max(0)<1e-5).reshape(6,14)
 assert valid.any(1).all(),valid.sum(1)
 winners=np.where(valid,score,-np.inf).argmax(1)
 return winners,score,valid
def frozen():
 locked('initial.sha256');locked('champion.sha256')
 return np.stack([np.fromfile('raw/'+name+'.bin','<f4') for name in names]),np.array([a for a,s in lines])
def select():
 locked('initial.sha256')
 replay()
 assert not Path('LOCK.md').exists()
 d,arms=candidates()
 err=np.stack([parity(d,arms,b) for b in train])
 print('eligible', (err.max(0)<1e-5).reshape(6,14).sum(1),flush=True)
 x,h=map(np.stack,zip(*[native(b,n,d,arms,range(600001,600013)) for b,n in zip(train,[8,6])]))
 np.savez_compressed('raw/selection.npz',x=x,h=h,err=err)
 w,score,valid=rank(x,err)
 doc=['# 六份 B1 冠军冻结\n','初始清单 SHA-256 '+sha('initial.sha256')+'\n','候选编号自 0 起。原生两体各 12 个新生命，按预注册数值资格及适应度选拔。\n','|线|候选|合格数|适应度|SHA-256|','|---|---:|---:|---:|---|']
 files=[]
 for i,name in enumerate(names):
    p='raw/'+name+'.bin'
    d[14*i+w[i]].tofile(p)
    assert Path(p).stat().st_size==288
    files.append(p)
    doc.append(f'|{name}|{w[i]}|{valid[i].sum()}|{score[i,w[i]]:.9f}|{sha(p)}|')
 Path('LOCK.md').write_text('\n'.join(doc)+'\n')
 manifest('champion.sha256',files)
 manifest('freeze.sha256',['initial.sha256','LOCK.md','champion.sha256','select_b1.py','results/evolution.log','raw/selection.npz']+sorted(Path('raw').glob('*_train.npz')))
 locked('freeze.sha256')
 d,arms=frozen()
 post={b:parity(d,arms,b,True) for b in train}
 print(post)
 for m in post.values():
    assert m['parity']<1e-5 and m['external']==m['permutation']==0 and m['units']<.01
 Path('results/postfreeze.json').write_text(json.dumps(post,indent=2))
 manifest('clearance.sha256',['freeze.sha256','results/postfreeze.json'])
def clearance():
 locked('clearance.sha256');locked('freeze.sha256')
 d,arms=frozen()
 assert d.shape==(6,72)
 post=json.loads(Path('results/postfreeze.json').read_text())
 for b in train:
    m=post[b]
    assert m['parity']<1e-5 and m['external']==m['permutation']==0 and m['units']<.01
 return d,arms
if __name__=='__main__':select()

from gate import *
from host import check,native
from evolve import states,digest
indices=[25,40,55,70,85,100]
labels=[str(g)+'_'+k for g in indices for k in ['center','best']]
def validate(*locks):
 for f in locks:subprocess.run(['sha256sum','--quiet','-c',f+'.sha256'],check=True)
def reconstruct(limit=100):
 p=json.loads(Path('results/gate.json').read_text())['pop']
 os=[opt(seed,p) for a,seed in lines];pool=[]
 for g in range(1,limit+1):
    r=unpack(f'raw/g{g:02}.npz')
    q=[ask(o) for o in os]
    d=np.stack([a[0] for a in q])
    fit=synergy(r['s'])
    assert np.array_equal(r['dna'],digest(d)) and np.array_equal(r['fitness'],digest(fit))
    for i,o in enumerate(os):o.tell(q[i][1],q[i][2],fit[i])
    assert states(os).tobytes()==r['state'].tobytes()
    if g in indices:
        center=np.stack([np.r_[phi,o.mu] if g<=25 else o.mu for o in os]).astype('f')
        pool.extend([center,d[np.arange(6),fit.argmax(1)]])
 if pool:return np.stack(pool,axis=1)
def archive(file,replay,**data):
 if replay:
    saved=unpack(file)
    assert set(saved)==set(data)
    for k,x in data.items():
        assert saved[k].dtype==x.dtype and saved[k].shape==x.shape and saved[k].tobytes()==x.tobytes(),(file,k)
 else:np.savez_compressed(file,**data)
def select(pool,replay=False):
 assert pool.shape==(6,12,76)
 dna=pool.reshape(-1,76).copy()
 arms=np.repeat([a for a,s in lines],12)
 vals=[];hashes=[]
 for body,n in train.items():
    v,h=native(body,n,dna,arms,range(38201,38209))
    safe(v,n,1)
    vals.append(v);hashes.append(h)
    print('native selection',body,len(v)*8,flush=True)
 x=np.stack(vals);s=domains(x);fit=synergy(s).reshape(6,12)
 np.testing.assert_allclose(fit.ravel(),fitness(x),rtol=1e-13,atol=1e-14)
 winners=fit.argmax(1)
 archive('raw/selection.npz',replay,x=x,hashes=np.stack(hashes),fit=fit,pool=pool)
 return pool[np.arange(6),winners],winners,fit
def champions():
 validate('initial','champion')
 d=np.stack([np.fromfile('raw/'+name+'.bin','<f4') for name in names])
 assert d.shape==(6,76)
 return d
def post(d):
 res={}
 for body in ['quad','RoundedCube20']:
    z=unpack('raw/'+body+'_fixture.npz')
    res[body]=check(d,[a for a,s in lines],z['a'],z['y'])
    print('post-freeze',body,res[body],flush=True)
 return res
def freeze():
 validate('initial')
 assert not Path('LOCK.md').exists()
 d,w,f=select(reconstruct())
 for name,b in zip(names,d):b.tofile('raw/'+name+'.bin')
 with open('champion.sha256','x') as fp:
    for name in names:
        path='raw/'+name+'.bin'
        print(sha(path),'',path,file=fp)
 with open('LOCK.md','x') as fp:
    print('# B3b 六冠军冻结\n\n四训练体 38201..38208 原生 FP64。未访问盲项。\n',file=fp)
    for i,name in enumerate(names):print('*',name,labels[w[i]],f[i,w[i]],sha('raw/'+name+'.bin'),file=fp)
    for file in ['initial.sha256','selection.py','raw/selection.npz','champion.sha256']+sorted(map(str,Path('raw').glob('g*.npz'))):
        print(sha(file),'',file,file=fp)
 with open('freeze.sha256','x') as fp:
    subprocess.run(['sha256sum','LOCK.md','initial.sha256','champion.sha256','raw/selection.npz','selection.py',*sorted(Path('raw').glob('g*.npz'))],stdout=fp,check=True)
 validate('freeze')
 r=post(champions())
 Path('results/post.json').write_text(json.dumps(r,indent=2)+'\n')
 parity(r)
 with open('release.sha256','x') as fp:
    subprocess.run(['sha256sum','freeze.sha256','results/post.json'],stdout=fp,check=True)
 print('RELEASE PASS')
if __name__=='__main__':freeze()

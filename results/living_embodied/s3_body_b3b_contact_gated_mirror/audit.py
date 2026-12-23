from gate import *
def hashcheck(a,d):
 assert hashlib.sha256(a.tobytes()).digest()==d.tobytes()
def updates(limit=100):
 p=json.loads(Path('results/gate.json').read_text())['pop']
 gen=[np.random.default_rng(s) for s in (101,202,303)*2]
 mu=np.zeros((6,36));vel=mu.copy();sigma=mu+.28
 prev=0;pool=[]
 for g in range(1,limit+1):
    r=unpack(f'raw/g{g:02}.npz')
    if g==26:
        z=np.zeros((6,40))
        mu=np.hstack((z+phi,mu));sigma=np.hstack((z+.03,sigma));vel=np.hstack((z,vel))
    assert prev<float(r['seconds'])<=4800;prev=float(r['seconds'])
    assert np.array_equal(r['seeds'],np.arange(100000+2*g,100002+2*g))
    assert r['checks']==12*p*(2*12000+2*24000)
    assert (r['peaks'][:,0]<=24*12*p).all() and (r['peaks'][:,1:]<[160,24]).all()
    l=(r['s'][0]/.06).clip(-1,3);h=(r['s'][1]/.15).clip(-1,3)
    f=(l+h)/2;pos=f>0
    f[pos]*=.25+.75*np.sqrt(np.maximum(l[pos],0)*np.maximum(h[pos],0))
    hashcheck(f,r['fitness'])
    d=np.empty((6,p,76),'f');d[:,:,:40]=phi
    for i,rng in enumerate(gen):
        a=mu[i];v=vel[i];s=sigma[i]
        e=rng.standard_normal((p//2,len(a)))
        d[i,::2,-len(a):]=(a+s*e).clip(-4.5,4.5)
        d[i,1::2,-len(a):]=(a-s*e).clip(-4.5,4.5)
        order=f[i].argsort(kind='stable')
        ranks=np.linspace(-.5,.5,p)[order.argsort()]
        w=ranks.reshape(-1,2)
        grad=(((w[:,0]-w[:,1])/2)[:,None]*(e*s)).mean(0)
        size=np.linalg.norm(grad)
        if size>1e-12:
            v[:]=.85*v+.16*(grad/size)
            if np.linalg.norm(v)>.24:v[:]*=.24/np.linalg.norm(v)
            a[:]=(a+v).clip(-4.5,4.5)
        curvature=((w.mean(1)-ranks.mean())[:,None]*((e*e-1)/s)).mean(0)
        new=s*np.exp(.08*np.tanh(curvature))
        s[-36:]=new[-36:].clip(.025,.65)
        if g>=26:s[:40]=new[:40].clip(.005,.08)
    hashcheck(d,r['dna'])
    assert r['state'].tobytes()==np.hstack((mu,sigma,vel)).tobytes(),g
    if g>=25 and (g-25)%15==0:
        center=np.hstack([np.tile(phi,(6,1)),mu]) if g==25 else mu
        pool.extend([center.astype('f'),d[np.arange(6),f.argmax(1)]])
 if pool:return np.stack(pool,axis=1)
def engineering():
 import independent,native_gate
 from gpu_gate import fixtures
 s=json.loads(Path('results/gate.json').read_text())
 assert s==gate(s['pop'])
 native_gate.run(replay=True)
 assert fixtures()==s['parity']
 d=samples();errors=[]
 for name in train:
    if name in ['quad','RoundedCube20']:
        a=unpack('raw/'+name+'_fixture.npz')
        for arm in (0,1):
            for dna in d[:3]:
                u=independent.replay(dna,arm,a['a'],a['y'])
                v=native_gate.fixture(dna,arm,a['a'],a['y'])
                errors.append(np.max(abs(u[:,:v.shape[1]]-v)))
    r=unpack(f'raw/{name}_native.npz')
    obs=r['obs8'].astype(float).reshape(32,600,6)
    corr=np.array([np.corrcoef(x[:,:3].ravel(),x[:,3:].ravel())[0,1] for x in obs])
    np.testing.assert_allclose(corr,r['m8'][...,16].ravel(),atol=1e-7,rtol=0)
    assert np.array_equal(r['jump8'][...,:51],r['jump6'][...,:51])
    delta=(r['jump8'][...,51:]-r['jump6'][...,51:]).mean(-1)
    np.testing.assert_allclose(np.median(delta),s['bodies'][name]['paired'],atol=1e-13,rtol=0)
    gpu=unpack(f"raw/{name}_batch{s['pop']}.npz")['x'].astype(float)
    axes=gpu[:,10:16].reshape(-1,3,2).mean(-1)
    k=.25*axes.mean(-1)+.75*(np.cbrt(axes.clip(0).prod(-1)))
    np.testing.assert_allclose(k,gpu[:,0],atol=2e-7,rtol=0)
 assert max(errors)<1e-10
 print('NumPy vs C++ max |du|',max(errors))
if __name__=='__main__':
 updates(len(list(Path('raw').glob('g*.npz'))))
 engineering()

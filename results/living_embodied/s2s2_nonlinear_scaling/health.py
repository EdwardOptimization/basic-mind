import runtime
from train import np,expand,Path,utc,json,subprocess,csv
from streams import sequence
import ctypes as ct, hashlib

def check(name):
    subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)

def seal(name,files):
    with open(name+'.sha256','x') as fp:
        for f in files:
            f=Path(f)
            fp.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f)+'\n')
    check(name)

def build(tag):
    subprocess.run(['bash','build.sh','native',tag],check=True)
    lib=ct.CDLL('./tmp/'+tag+'.so')
    lib.simulate.restype=None
    return lib

def run(lib,body,a,cap,mode,seeds,plans,genes,health):
    n=len(seeds)
    size=0 if health else plans.shape[1]//3
    nb,nt=(48,9750) if health else (3*size,675*size)
    if plans.shape[-1]==5:plans=np.pad(plans,((0,0),(0,0),(0,1)))
    seeds=np.require(seeds,dtype='i',requirements='C')
    plans=np.require(plans,dtype='d',requirements='C')
    dna=expand(genes)
    assert dna.shape==(n,72) and plans.shape==(n,nb,6)
    blocks=np.zeros((n,nb,6))
    trace=np.empty((n,nt,4))
    hashes=np.zeros((n,3,32),'uint8')
    checks=np.zeros((n,8))
    arr=[seeds,plans,dna,blocks,trace,hashes,checks]
    lib.simulate(f'raw/{body}.xml'.encode(),n,a,cap,mode,size,*(ct.c_void_p(q.ctypes.data) for q in arr))
    assert all(np.isfinite(q).all() for q in arr)
    assert not checks[:,0].any() and (checks[:,2]==(size*375*4 if mode==1 else 0)).all()
    assert (checks[:,3]==nt*4).all()
    assert (np.diff(trace[:,:,0],axis=1)>=0).all() and trace[:,:,0].max()<=cap
    assert np.array_equal(blocks[:,-1,3],checks[:,1])
    if not health:
        assert not trace[:,475*size:,1:3].any() and (trace[:,475*size-1:,0]==trace[:,475*size-1:475*size,0]).all()
        assert hashes.any(2).all()
    if cap==0 or mode==2:assert not trace[:,:,:2].any()
    if mode==2:assert not trace[:,:,:3].any()
    assert (hashes[:,0].any(1)).all()
    assert np.all((trace[:,:,3]==0)|(trace[:,:,3]==1))
    lengths=[375]*18+[100]*30 if health else [375]*size+[100]*size+[200]*size
    for j,t in enumerate(np.cumsum(lengths)):
        segment=trace[:,t-lengths[j]:t]
        assert np.array_equal(segment[:,:,3].mean(1),blocks[:,j,0])
        assert np.array_equal(segment[:,-1,0],blocks[:,j,3])
        assert np.allclose(segment[:,:,1:3].sum(1),blocks[:,j,4:],rtol=1e-13,atol=1e-13)
    return dict(seeds=seeds,plans=plans,blocks=blocks,trace=trace,hashes=hashes,checks=checks)

def archive(path,data,replay):
    if replay:
        with np.load(path) as old:
            for k,x in data.items():
                y=old[k]
                if k=='checks':x,y=x[:,[0,1,2,3,6,7]],y[:,[0,1,2,3,6,7]]
                assert np.ascontiguousarray(x).tobytes()==np.ascontiguousarray(y).tobytes(),(path,k)
    else:
        assert not Path(path).exists()
        np.savez_compressed(path,**data)
    assert Path(path).stat().st_size<30_000_000

def select(lib,panel,replay=False):
    seeds=np.tile(np.arange(7001,7017),8)
    plans=np.stack([sequence(s) for s in seeds])
    scores=np.empty((4,8,2,16,5))
    for a,arm in enumerate('ABCD'):
        genes=np.repeat(panel[a].reshape(8,64),16,axis=0)
        for i,body in enumerate(('quad','crawler')):
            d=run(lib,body,a,24,0,seeds,plans,genes,True)
            archive(f'raw/selection_{arm}_{body}.npz',d,replay)
            y=d['blocks']
            u=y[:,:,0]@np.repeat([375.,100.],[18,30])/9750
            k1=y[:,:18,1].mean(1)
            k2=y[:,18:,1].mean(1)
            scores[a,:,i]=np.column_stack((u,k1,k2,y[:,-1,3],u**3*np.maximum(0,.25*k1+.75*k2))).reshape(8,16,5)
            print(utc(),arm,body,'health',flush=True)
    wins=scores[...,4].mean((2,3)).argmax(1)
    champs=panel.reshape(4,8,64)[np.arange(4),wins]
    assert champs.nbytes==1024
    archive('raw/champions.npz',dict(dna=champs,index=wins,scores=scores),replay)
    if not replay:
        with open('results/selection.csv','x') as f:
            w=csv.writer(f);w.writerow('arm candidate rep slot U K1 K2 active fitness selected'.split())
            for a,j in np.ndindex(4,8):
                w.writerow(['ABCD'[a],j,j//4,['70','85','100','best'][j%4],*scores[a,j].mean((0,1)),int(wins[a]==j)])
    return champs,wins

if __name__=='__main__':
    import replay
    check('before')
    check('initial')
    check('protocol')
    panel,audit=replay.replay()
    assert len(audit)==100
    seal('training',['initial.sha256','protocol.sha256','results/evolution.csv','raw/panel.npz',*sorted(Path('raw').glob('gen*.npz'))])
    champs,wins=select(build('health'),panel)
    seal('champion',['raw/champions.npz','results/selection.csv',*sorted(Path('raw').glob('selection*.npz'))])
    with open('LOCK.md','x') as f:
        f.write('# S2-S2 四冠冻结\n\n'+utc()+'。健康种子 7001–7016，两身体等权。按预定 U³ 评分选冠，后续不重训。\n\n')
        for a,j in enumerate(wins):
            f.write(f"- {'ABCD'[a]} 候选 {j}，256 B，SHA-256 `{hashlib.sha256(champs[a]).hexdigest()}`\n")
        f.write('\n工程检查通过前继续封存。\n')
    seal('frozen',['LOCK.md','champion.sha256','training.sha256','protocol.sha256','initial.sha256','before.sha256'])
    for group in ['before','initial','protocol','training','champion','frozen']:check(group)
    subprocess.run([__import__('sys').executable,'-B','gates.py','champion'],check=True)
    assert json.load(open('results/champion.json'))['passed']
    seal('clearance',['results/champion.json','frozen.sha256'])
    print('CHAMPION GATES PASS',utc(),flush=True)

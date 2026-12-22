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
    nb,nt=(46,9000) if health else (96,21600)
    seeds=np.require(seeds,dtype='i',requirements='C')
    plans=np.require(plans,dtype='d',requirements='C')
    dna=expand(genes)
    assert dna.shape==(n,72) and plans.shape==(n,nb,4)
    blocks=np.zeros((n,nb,6))
    trace=np.empty((n,nt,3))
    hashes=np.zeros((n,3,32),'uint8')
    checks=np.zeros((n,8))
    arr=[seeds,plans,dna,blocks,trace,hashes,checks]
    lib.simulate(f'raw/{body}.xml'.encode(),n,a,cap,mode,int(health),*(ct.c_void_p(q.ctypes.data) for q in arr))
    assert all(np.isfinite(q).all() for q in arr)
    assert not checks[:,0].any() and (checks[:,2]==(48000 if mode==1 else 0)).all()
    assert (checks[:,3]==nt*4).all()
    assert (np.diff(trace[:,:,0],axis=1)>=0).all() and trace[:,:,0].max()<=cap
    assert np.array_equal(blocks[:,-1,3],checks[:,1])
    if not health:
        assert not trace[:,15200:,1:].any() and (trace[:,15199:,0]==trace[:,15199:15200,0]).all()
        assert hashes.any(2).all()
    if cap==0 or mode==2:assert not trace[:,:,:2].any()
    if mode==2:assert not trace.any()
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
            d=run(lib,body,a,16,0,seeds,plans,genes,True)
            archive(f'raw/selection_{arm}_{body}.npz',d,replay)
            y=d['blocks']
            u=y[:,:,0]@np.repeat([375.,100.],[16,30])/9000
            k1=y[:,:16,1].mean(1)
            k2=y[:,16:,1].mean(1)
            scores[a,:,i]=np.column_stack((u,k1,k2,y[:,-1,3],u*np.maximum(0,.25*k1+.75*k2))).reshape(8,16,5)
            print(utc(),arm,body,'health',flush=True)
    wins=scores[...,4].mean((2,3)).argmax(1)
    champs=panel.reshape(4,8,64)[np.arange(4),wins]
    assert champs.nbytes==1024
    archive('raw/champions.npz',dict(dna=champs,index=wins,scores=scores),replay)
    if not replay:
        with open('results/selection.csv','x') as f:
            w=csv.writer(f);w.writerow('arm candidate rep slot U K1 K2 active fitness selected'.split())
            for a,j in np.ndindex(4,8):
                w.writerow(['ABCD'[a],j,j//4,['55','65','75','best'][j%4],*scores[a,j].mean((0,1)),int(wins[a]==j)])
    return champs,wins
if __name__=='__main__':
    check('initial');check('protocol')
    assert len(list(csv.DictReader(open('results/evolution.csv'))))==600
    seal('training',sorted(Path('raw').glob('gen*.npz'))+['raw/panel.npz','results/evolution.csv','results/pre.json','results/probe.json','results/coverage.json'])
    champs,wins=select(build('selection'),np.load('raw/panel.npz')['dna'])
    seal('champion',['raw/champions.npz','results/selection.csv'])
    with open('LOCK.md','x') as f:
        print('# S2-S1 四冠冻结',utc(),'\n\n健康选冠后冻结，每臂一份 256 B 原始 FP32 序列。通过冻结后一次工程验收方可解封。\n',file=f)
        for arm,q,j in zip('ABCD',champs,wins):
            print('-',arm,'候选',j,'SHA256',hashlib.sha256(q.tobytes()).hexdigest(),file=f)
    seal('frozen',['LOCK.md','LOCK.initial.md','initial.sha256','protocol.sha256','training.sha256','champion.sha256','raw/champions.npz',*sorted(Path('raw').glob('selection*.npz'))])
    subprocess.run(['python3','-B','gates.py','champion'],check=True)
    check('frozen')
    assert json.loads(Path('results/champion.json').read_text())['passed']
    seal('unseal',['frozen.sha256','results/champion.json'])

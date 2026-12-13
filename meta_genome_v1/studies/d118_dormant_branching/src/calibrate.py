"""Only control programs on the opened historical inputs. No candidate can be submitted here."""
from abi import *
import importlib.util
PREDECESSOR='development_d117_20261213_1512'
GENOME='6d01eb921b029f225c27fa17dd40e92c2b8014cef8f8be29efd51597ed3b424a'
REG='6b4337b7f9ceae4fb1d560ce6681430262e94413cb35033e26ce8b658bd054c4'
SEAL='7e5b5a5e1ff1a4b71a87dac01c79c1bc5640350617f7de1b10c58b1ccf1e10a1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summary(worlds,tape):
    trials=tape.shape[-1]
    y=np.array([4,2,24,-48])[tape[:,0:trials].astype('i4')//64%4]
    cols=(201,202) if trials==1024 else (201,202,221,222,223,224)
    score=np.zeros(4,'i8')
    for key,seq in zip(worlds[:,0],y):
        times=[384*(j+1)+turn(key,n) for j,n in enumerate(cols)]
        for i in range(0,len(times),2):
            a,b=times[i:i+2];hit=seq[a:a+128]==24
            score+=[seq[a-128:a].sum(),seq[b:b+128].sum(),int(hit.argmax()) if hit.any() else 128,1]
    return score
def old_abi(path):
    mod=importlib.util.spec_from_file_location('predecessor',path)
    old=importlib.util.module_from_spec(mod);mod.loader.exec_module(old)
    return old
def calibrate(root,scratch,out):
    assert __debug__ and sys.dont_write_bytecode
    d17=root.parent/PREDECESSOR
    d16=root.parent/'development_d116_20261213_1405'
    assert sha(root/'PROTOCOL.md')==REG and sha(d17/'SHA256SUMS')==SEAL
    assert sha(d16/'SHA256SUMS')=='264ff590069287a9d79c626ff0db1287faaf9a9e61e87390edcd79374fa9dea0'
    for name in ('d16','d17','now'):(scratch/name).mkdir()
    a=old_abi(d16/'src/genome1.py');b=old_abi(d17/'src/abi.py')
    old0=a.compile_one(scratch/'d16','independent','lock')
    old1=b.compile_one(scratch/'d17','independent','local')
    current=compile_one(scratch/'now','cpp')
    judge=compile_one(scratch/'now','independent')
    tic=time.perf_counter()
    results={}
    for name,steps,arm in [('anchor',1024,0),('single',1024,1),('triple',2560,1)]:
        codes=[];paired=[];per_seed=[];totals=np.zeros(4,'i8');shared_count=0;boundary_changes=0
        group='a100' if not arm else name
        for i in range(16):
            source=d17 if arm else d16
            with np.load(source/'fields'/f'{group}_{i:02}.npz',allow_pickle=False) as archive:
                j=2 if arm else 0
                prev=archive['genomes'][j:j+1].copy()
                assert int(prev[0,200])==j and not prev[0,201:].any()
                policy=prev.copy()
                policy[0,200]=arm
                assert int(policy[0,200]) in (0,1)
                codes.append(policy[0,:200])
                reference=archive['records'][j]
                stored=archive['trace'][j]
                sample=archive['detail'][j]
                worlds=archive['worlds']
            per_seed.append(summary(worlds,stored))
            totals+=per_seed[-1]
            for start in range(0,512,128):
                chunk=worlds[start:start+128]
                x,d,_=simulate(current,policy,chunk,steps,True)
                scalar,u,_=simulate(judge,policy,chunk,steps,True)
                identical(x,scalar);identical(d,u)
                del u
                original,c,_=(b if arm else a).simulate(old1 if arm else old0,prev,chunk,steps,True,2)
                identical(x[...,:64],original[...,:64])
                identical(x[0,:,:64],reference[start:start+128,:64])
                identical(d[...,:16],c[...,:16])
                identical(compact(d)[0],stored[start:start+128])
                if start==0:identical(c[0,0],sample)
                if arm:
                    identical(d[...,20:22],c[...,20:22])
                    identical(d[...,22]&0xffffff,c[...,22]&0xffffff)
                    identical(d[...,23]&0xffffff,c[...,24]&0xffffff)
                    identical(d[...,25],c[...,29])
                    # Old event 28 is before and after THIS credit. The new event 24
                    # snapshots the final tag after BOTH credits and peer rebinding.
                    # On shared slots the second pre-state certifies the first post-state.
                    same=(c[:,:,::2,6]&255)==(c[:,:,1::2,6]&255)
                    old_tags=c[...,28].copy()
                    first=old_tags[:,:,::2];second=old_tags[:,:,1::2]
                    identical(first[same]>>16,second[same]&65535)
                    shared_count+=int(same.sum())
                    boundary_changes+=int(np.count_nonzero((first[same]>>16)!=(second[same]>>16)))
                    first[same]=(first[same]&65535)|(second[same]&0xffff0000)
                    identical(d[...,24],old_tags)
                    identical(d[...,35][:,:,1::2][:,:,-1],x[...,90].view('u4'))
                    identical(x[...,90:93],original[...,[78,76,77]])
                paired.append([i,start,digest(x),digest(d),digest(c)])
                del c,d
        assert digest(np.stack(codes))==GENOME
        groups=np.stack(per_seed)
        # Retain the archived order of operations including the last bit of the mean.
        v=(groups[:,:3]/groups[:,3,None]/np.array([128,128,1])).mean(0)
        if arm:
            with np.load(d17/f'windows_{name}.npz',allow_pickle=False) as stored:
                for j,key in enumerate(['pre','return','lag']):
                    eq(groups[:,j],stored[key][:,2].reshape(16,-1).sum(1))
        if name=='anchor':
            assert [round(float(v[0]),3),round(float(v[1]),3)]==[14.126,5.582]
        else:
            control=json.loads((d17/'statistics.json').read_text())['panels'][name]['means']
            eq(v,[control[k][2] for k in ('pre','return','lag')])
        results[name]=dict(n=8192,arm=arm,pre=float(v[0]),restore=float(v[1]),lag=float(v[2]),
                           shared=shared_count,intermediate_changes=boundary_changes,
                           moves=8192*steps*2,integral=totals.tolist(),hashes=paired)
        print('calibrated',name,'averages',v,'elapsed',round(time.perf_counter()-tic,2),flush=True)
    save(out,'calibration.json',results)
if __name__=='__main__':calibrate(*[Path(arg).resolve() for arg in sys.argv[1:]])

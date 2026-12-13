"""One locked evaluation. There is no ranking, mutation or selection in this program."""
from genome1 import *
import base64
REPS=16
WORLDS=512
ATTEMPTS=1024
BATCH=64
ARMS=33
OFFSET=20_000_000
FORK=1<<30
PREVIOUS='development_d115_20261213_1335'
CONTRACT='75247830f6418c366f30212a2c7795c64e0b86d5b68fff07248dbeed8e289cde'
RELEASE='73f1f51a4019314712830337907b2fd5e9acf0a2a6b3972259b0c1e2e7acde14'
SEAL='65d4210a9769dbb9576e018f2cd9a0a740286316a5fa88e807ef1327c5d8d162'
PANEL='8940f0076f9e3c357cde25da3b4be6bbaeb96815ec9e975fb9a243699a04b3df'
GATES=('tuned','blank','sham','repeat24','probe_changes','earlier','after_return','less_injury')
TYPES=('rtx','a100')
def file_id(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def encode(x):return dict(raw=base64.b64encode(x.tobytes()).decode('ascii'),sha=digest(x))
def recover(record,dtype,shape):
    payload=base64.b64decode(record['raw'],validate=True)
    arr=np.frombuffer(payload,dtype).reshape(shape)
    assert digest(arr)==record['sha']
    return arr
def worlds():
    size=REPS*WORLDS
    ids=np.arange(OFFSET,OFFSET+size,dtype=np.uint64)
    h=np.random.default_rng([116,20261213,1])
    d=np.zeros((size,WORDS),np.uint32)
    d[:,0]=ids*2654435761+0x640db9d7
    d[:,1]=116
    d[:,2]=h.integers(2,5,size)
    d[:,3]=6
    d[:,4]=h.choice((0,4,5),size)
    d[:,5]=h.integers(3,size=size)
    d[:,6]=h.choice((0,3,15,31),size)
    d[:,8]=np.random.default_rng([116,20261213,2]).integers(2**32,size=size,dtype=np.uint32)
    return d.reshape(REPS,WORLDS,WORDS)
def programs(parent):
    assert file_id(parent/'SHA256SUMS')==SEAL and file_id(parent/'release.json')==RELEASE
    prev=json.loads((parent/'release.json').read_text())
    assert prev['holdout']==CONTRACT and prev['panel']==PANEL and prev['range_used'][1]<OFFSET
    for file,code in prev['files'].items():assert file_id(parent/file)==code
    for file in ('genome1.py','mg1_cell.h','mg1_field.h','mg1_alternate.h','training_axes.py'):
        assert file_id(SRC/file)==file_id(parent/'src'/file)
    fixed=np.load(parent/'deployment.npy',allow_pickle=False)
    assert digest(fixed)==PANEL and fixed.shape==(REPS,32,WIDTH)
    assert not fixed[:,0,200:].any()
    assert fixed[:,0,:200].tobytes()==(parent/'v1_all.bin').read_bytes()
    arms=json.loads((parent/'design.json').read_text())['arms']+['fork_no_seek']
    g=np.concatenate((fixed,mode(fixed[:,0:1],FORK)),axis=1)
    return arms,g
def source_ids():
    return {p.name:file_id(p) for p in sorted(SRC.iterdir()) if p.suffix in ('.py','.cc','.cu','.h')}
def prepare(root):
    assert sys.byteorder=='little'
    names,g=programs(root.parent/PREVIOUS)
    w=worlds()
    ids=list(range(OFFSET,OFFSET+REPS*WORLDS))
    for i,chip in enumerate(TYPES):
        save(root,chip+'.json',[f'{chip}_{r:02}' for r in range(REPS)])
    save(root,'design.json',dict(stage=116,contract=CONTRACT,release=RELEASE,seal=SEAL,panel=PANEL,
        seeds=list(range(REPS)),world_ids=ids,attempts=ATTEMPTS,chunk=BATCH,actions=2,
        arms=names,abi=WIDTH,fields=NAMES,criteria=GATES,bootstrap=100000,random=1160913,
        fork_mask=FORK,worlds=encode(w),programs=encode(g),source=source_ids()))
    print('world range',ids[0],ids[-1],'world hash',digest(w),'programs',digest(g))
    print('bodies',REPS*WORLDS*ARMS,'moves',REPS*WORLDS*ARMS*ATTEMPTS*2)
    print('design',file_id(root/'design.json'))
def inputs(root):
    if not __debug__ or sys.byteorder!='little':raise RuntimeError('assertions and little-endian host required')
    spec=json.loads((root/'design.json').read_text())
    assert (spec['stage'],spec['release'],spec['contract'],spec['seal'],spec['panel'])==(116,RELEASE,CONTRACT,SEAL,PANEL)
    for name,code in spec['source'].items():assert file_id(SRC/name)==code,name
    assert tuple(spec['criteria'])==GATES and spec['fields']==NAMES
    assert spec['attempts']==ATTEMPTS and spec['chunk']==BATCH and spec['actions']==2
    assert spec['seeds']==list(range(REPS)) and spec['world_ids']==list(range(OFFSET,OFFSET+REPS*WORLDS))
    names=spec['arms']
    assert len(names)==len(set(names))==ARMS and names[0]=='v1' and names[-1]=='fork_no_seek'
    w=recover(spec['worlds'],'<u4',(REPS,WORLDS,WORDS))
    g=recover(spec['programs'],np.int8,(REPS,ARMS,WIDTH))
    assert digest(g[:,:-1])==PANEL
    eq(g[:,-1],mode(g[:,0],FORK))
    fixed=g[:,0].copy();fixed[:,84:104]=0
    eq(g[:,names.index('cut_brake')],fixed)
    assert np.all(w[...,1]==116) and np.all(w[...,3]==6) and np.all(w[...,7]==0)
    assert np.min(w[...,2])>=2 and np.max(w[...,2])<=4
    assert np.unique(w[...,0]).size==REPS*WORLDS
    return names,g,w
def turn(seed,source):
    k=(int(seed)+0x6c8e9cf5*source)%2**32
    for bits,prime in ((16,0x7feb352d),(15,0x846ca68b)):
        k=((k^(k>>bits))*prime)%2**32
    return (k^(k>>16))%128
def compact(trace):
    a=trace[:,:,0::2,:];b=trace[:,:,1::2,:]
    y=b[...,13]&255
    code=np.where(y==4,0,np.where(y==2,1,np.where(y==24,2,3))).astype(np.uint16)
    if not ((y==4)|(y==2)|(y==24)|(y==208)).all():raise ValueError('payoff code')
    out=(code<<6)|((b[...,13]>>24).astype(np.uint16)<<14)
    for i,v in enumerate((a,b)):
        x=v[...,5]
        out|=((x&255).astype(np.uint16)<<(3*i))
        out|=(((v[...,6]>>26)&1).astype(np.uint16)<<(8+i))
        out|=(((x>>16)&1).astype(np.uint16)<<(10+i))
        out|=(((x>>24)&1).astype(np.uint16)<<(12+i))
    return out
def identical(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype or not np.array_equal(a,b):raise ValueError('record mismatch')
def check_prefix(raw,tape,w):
    # Compare the entire history in all sixteen fields before the treatment changes.
    for j,seed in enumerate(w[:,0]):
        t=2*(384+turn(seed,201))
        identical(tape[0,j,:t],tape[-1,j,:t])
        identical(tape[0,j,t,:5],tape[-1,j,t,:5])
        if bool((tape[-1,j,t:,5]>>16&1).any()):raise ValueError('probe after cutoff')
    assert not raw[...,59].any() and not raw[-1,:,27].any()
    assert (raw[...,28]==256).all() and (raw[...,61]==2*ATTEMPTS).all()
    # No intermediate payment, no entry label, same motor randomness for all arms.
    assert not (tape[:,:,0::2,13]&0xff00ffff).any()
    assert np.all(tape[...,10]==tape[:1,...,10])
    assert np.all(tape[:,:,0::2,:3]==tape[:1,:,0::2,:3])
    assert np.all(tape[:,:,0::2,8]>>24==1)
    assert np.all(tape[...,12]<=264) and np.all(tape[...,15]<=264)
def packet_result(lib,independent,g,w):
    archive=[];encoded=[];hashes=[];witness=[];times=[]
    for j in range(0,WORLDS,BATCH):
        z=w[j:j+BATCH]
        a,d,tc=simulate(independent,g,z,ATTEMPTS,True,2)
        if lib:
            b,f,tg=simulate(lib,g,z,ATTEMPTS,True,2)
            identical(a,b);identical(d,f)
            del d
        else:
            b,f,tg=a,d,np.zeros(2)
            del d
        check_prefix(b,f,z)
        compacted=compact(f)
        hashes.append(np.stack([checksum(x) for x in (g,z,b,f,compacted)]))
        encoded.append(compacted);archive.append(b)
        if j==0:witness.append(f[:,0].copy())
        times.append([*tg,*tc])
        del f
    return dict(records=np.concatenate(archive,axis=1),trace=np.concatenate(encoded,axis=1),
                detail=witness[0],hashes=np.stack(hashes),worlds=w,genomes=g,times=np.asarray(times))
def run(root,request):
    names,policies,layouts=inputs(root)
    jobs=json.loads((root/request).read_text())
    chip=jobs[0].split('_')[0]
    assert chip in TYPES and jobs==[f'{chip}_{s:02}' for s in range(REPS)]
    name,arch=hw()
    assert ('5080' if chip=='rtx' else 'A100') in name
    device=compile_one(root,'device','lock')
    witness=compile_one(root,'independent','lock')
    print('identity',name,arch,file_id(root/'design.json'),flush=True)
    t=time.perf_counter()
    for s,key in enumerate(jobs):
        result=packet_result(device,witness,policies[s],layouts[s])
        npz(root,'fields/'+key+'.npz',**result,device=np.asarray(name),arch=np.asarray(arch),
            design=np.asarray(file_id(root/'design.json')),direct=np.array([WORLDS*ARMS*ATTEMPTS*2*EVENT],np.int64))
        print('checked',s+1,'of',REPS,'elapsed',round(time.perf_counter()-t,1),flush=True)
def replay(root,fields):
    names,g,w=inputs(root)
    witness=compile_one(root,'independent','lock')
    for i in range(REPS):
        result=packet_result(None,witness,g[i],w[i])
        for chip in TYPES:
            with np.load(fields/f'{chip}_{i:02}.npz') as data:
                for key,v in result.items():
                    if key!='times':identical(v,data[key])
        print('scalar replay checked',i+1,flush=True)
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    if sys.argv[2]=='prepare':prepare(root)
    elif sys.argv[2]=='replay':replay(root,Path(sys.argv[3]))
    else:run(root,sys.argv[2])

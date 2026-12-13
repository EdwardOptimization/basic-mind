"""Single locked D118 submission. No training or selection."""
from abi import *
from calibrate import GENOME,REG,SEAL,PREDECESSOR,sha
import base64

N=16
W=512
CHUNK=128
REPS=('single','triple','novel')
DUR={'single':1024,'triple':2560,'novel':1024}
ARM=('v1-Anchor','Scalar-Stiffness','Dormant-Branch-Only','Full-Dormant-Shield')
DEPLOY='development_d115_20261213_1335'
WORK=(16,16,5,20,30,32,32)
JOBS=[f'{s}_{i:02}' for s in REPS for i in range(N)]
SHIFT=(201,202,221,222,223,224)
OFFSETS=(23_000_000,24_000_000,25_000_000)
def encode(x):
    return dict(raw=base64.b64encode(x.tobytes()).decode('ascii'),sha=digest(x))
def extract(obj,dtype,shape):
    data=base64.b64decode(obj['raw'],validate=True)
    a=np.frombuffer(data,dtype).reshape(shape)
    assert digest(a)==obj['sha']
    return a
def fresh(level):
    size=N*W
    ids=np.arange(OFFSETS[level-1],OFFSETS[level-1]+size,dtype=np.uint64)
    r=np.random.default_rng([118,20261213,level,1])
    m=np.zeros((size,9),np.uint32)
    m[:,0]=ids*2654435761+0x640db9d7
    m[:,1]=118 if level==3 else 116
    m[:,2]=r.integers(2,5,size)
    m[:,3]=6
    m[:,4]=r.choice((0,4,5),size)
    m[:,5]=r.integers(3,size=size)
    m[:,6]=r.choice((0,3,15,31),size)
    m[:,8]=np.random.default_rng([118,20261213,level,2]).integers(2**32,size=size,dtype=np.uint32)
    return m.reshape(N,W,9)
def prepare(root):
    assert sha(root/'PROTOCOL.md')==REG
    prior=root.parent/PREDECESSOR
    assert sha(prior/'SHA256SUMS')==SEAL
    opened=json.loads((prior/'design.json').read_text())
    assert opened['genes']==GENOME and opened['offsets'][-1]+N*W<OFFSETS[0]
    calibrated=json.loads((root/'calibration.json').read_text())
    assert all(len(calibrated[s]['hashes'])==64 for s in ('anchor','single','triple'))
    assert round(calibrated['anchor']['pre'],3)==14.126 and round(calibrated['anchor']['restore'],3)==5.582
    assert round(calibrated['single']['restore'],2)==10.16 and round(calibrated['triple']['restore'],2)==9.26
    dep=root.parent/DEPLOY
    assert sha(dep/'v1_all.bin')==GENOME and opened['range_used'][1]<OFFSETS[0]
    panel=np.frombuffer((dep/'v1_all.bin').read_bytes(),np.int8).reshape(N,200)
    g=np.zeros((N,4,204),np.int8)
    g[:,:,:200]=panel[:,None,:];g[:,:,200]=np.arange(4)
    worlds=np.stack([fresh(i) for i in (1,2,3)])
    all_ids=np.concatenate([extract(opened['worlds'],'<u4',(3,N,W,9)),worlds])
    assert np.unique(all_ids[...,0]).size==6*N*W
    assert not list((root/'fields').iterdir())
    ids={f.name:sha(f) for f in sorted(SRC.iterdir()) if f.suffix in ('.py','.cc','.h','.cu')}
    save(root,'design.json',dict(stage=118,registration=REG,archive=SEAL,calibration=sha(root/'calibration.json'),
        source=ids,programs=encode(g),worlds=encode(worlds),panel=REPS,offsets=OFFSETS,length=DUR,
        jobs=JOBS,training=opened['range_used'],opened=opened['offsets'],arm=ARM,genes=GENOME,
        abi=204,body=604,heap=264,work=WORK,words=EVENT,metrics=NAMES,N=N,W=W,batch=CHUNK,
        shift=SHIFT,threshold=[19,20],confidence=[12,100000,1180913]))
    save(root,'a100.json',JOBS)
    inputs(root)
    print('registration',REG,'design',sha(root/'design.json'))
    print('programs',digest(g),'worlds',digest(worlds))
    print('new worlds',[(x,x+N*W-1) for x in OFFSETS],'old ids',opened['offsets'],'training',opened['range_used'])
    print('frozen programs',GENOME,'jobs',len(JOBS),'lives',N*W*12,'actions',sum(DUR.values())*N*W*8)
def inputs(root):
    if sys.byteorder!='little' or not __debug__:raise RuntimeError('little endian and Python asserts required')
    s=json.loads((root/'design.json').read_text())
    assert (s['stage'],s['registration'],s['archive'])==(118,REG,SEAL)
    assert s['jobs']==JOBS and s['length']==DUR and s['arm']==list(ARM)
    assert s['batch']==CHUNK and s['metrics']==NAMES and s['work']==list(WORK)
    assert s['confidence']==[12,100000,1180913] and s['shift']==list(SHIFT) and s['threshold']==[19,20]
    for f,d in s['source'].items():assert sha(SRC/f)==d,f
    g=extract(s['programs'],np.int8,(N,4,204))
    z=extract(s['worlds'],'<u4',(3,N,W,9))
    for j in range(4):
        assert digest(g[:,j,:200])==GENOME and np.all(g[:,j,200:].copy().view('<u4')==j)
    assert np.unique(z[...,0]).size==3*N*W
    for i,k in enumerate(OFFSETS):
        ids=np.arange(k,k+N*W,dtype=np.uint64)
        eq(z[i,...,0].ravel(),(ids*2654435761+0x640db9d7).astype('<u4'))
        assert np.all(z[i,...,1]==(118 if i==2 else 116))
    assert np.all(z[...,3]==6) and not z[...,7].any()
    return g,z
def unpack_job(g,z,job):
    group,num=job.split('_');i=int(num)
    return g[i],z[REPS.index(group),i],DUR[group]
def check_work(records,tape,steps):
    assert records.shape[-1]==96 and tape.shape[-2:]==(2*steps,36)
    assert np.all(records[...,64:71]==np.asarray(WORK)*2*steps)
    assert np.all(records[...,[4,12,61]]==2*steps)
    assert not records[...,[59,79]].any() and np.all(records[...,18]<=264)
    assert np.all(records[...,19]<=16) and not (tape[:,:,::2,13]&0xff00ffff).any()
    assert (tape[:,:,1::2,13]>>24==2).all()
    assert np.all(tape[...,10]==tape[:1,...,10])
    assert np.all(tape[:,:,::2,:3]==tape[:1,:,::2,:3])
    assert np.all(tape[...,19]==0x10051010) and np.all(tape[...,27]==0x00012010)
    assert np.all(tape[...,35][:,:,::2]==tape[...,35][:,:,1::2])
    assert not (tape[:3,:,:,30]&1).any()
    assert not records[:2,:,72:77].any() and not records[:2,:,80:90].any()
    assert np.array_equal(records[...,88],records[...,75]+records[...,76])
    guard=tape[3,:,:,30]&1
    # No change to either actions or state before the readout intervention can operate.
    for j in range(tape.shape[1]):
        k=int(guard[j].argmax()) if guard[j].any() else 2*steps
        last=(k//2)*2
        identical(tape[2,j,:last],tape[3,j,:last])
        identical(tape[2,j,last:k,:13],tape[3,j,last:k,:13])
        identical(tape[2,j,k:k+1,:5],tape[3,j,k:k+1,:5])
def packet(g,w,steps,lib,scalar,observer=None):
    blocks=[];traces=[];hashes=[];profile=[]
    for i in range(0,W,CHUNK):
        subset=w[i:i+CHUNK]
        a,x,tc=simulate(scalar,g,subset,steps,True,2)
        if lib is not None:
            b,y,tg=simulate(lib,g,subset,steps,True,2)
            identical(a,b);identical(x,y)
            del a,x
        else:
            b,y,tg=a,x,[0.,0.]
            del a,x
        check_work(b,y,steps)
        trace=compact(y)
        hashes.append(np.stack([checksum(v) for v in (g,subset,b,y,trace)]))
        if observer:observer(i,b,y,trace)
        if not i:sample=y[:,0].copy()
        blocks.append(b);traces.append(trace);profile.append([*tg,*tc])
        del y
    return dict(records=np.concatenate(blocks,1),trace=np.concatenate(traces,1),detail=sample,
                hashes=np.stack(hashes),worlds=w,genomes=g,times=np.array(profile))
def run(root,req):
    g,z=inputs(root)
    assert json.loads((root/req).read_text())==JOBS
    name,arch=hw()
    assert 'A100' in name and arch=='80'
    lib=compile_one(root,'device')
    judge=compile_one(root,'independent')
    print('start',name,arch,sha(root/'design.json'),flush=True)
    start=time.perf_counter()
    for name0 in JOBS:
        policy,w,length=unpack_job(g,z,name0)
        result=packet(policy,w,length,lib,judge)
        npz(root,'fields/'+name0+'.npz',**result,device=np.asarray(name),arch=np.asarray(arch),
            design=np.asarray(sha(root/'design.json')),compared=np.asarray([len(w)*len(policy)*2*length*EVENT,
            BINS*len(w)*len(policy)],np.int64))
        print('checked',name0,'seconds',round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    if sys.argv[2]=='prepare':prepare(root)
    else:run(root,sys.argv[2])

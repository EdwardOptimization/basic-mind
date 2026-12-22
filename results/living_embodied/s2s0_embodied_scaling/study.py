import runtime
import ctypes as ct,subprocess,sys,csv,json,hashlib
from pathlib import Path
from functools import lru_cache
from streams import sequence,np
from train import utc
ARMS='ABCD'
TRAIN=('quad','crawler')
CAPS=(4,8,16,32,64)
SIZES=(8,8,16,16)
HEALTH=['A','B']+[a+str(m) for a in 'CD' for m in CAPS]
MAIN=['A','B','C16','D16','C32','D32']
HURT=[a+'-Injury' for a in MAIN]
CONTROLS=['B-NoPlastic','D-NoPlastic','D-WrongTarget','D-DoubleScale']
ALL=HEALTH+HURT+CONTROLS
def spec(name):
    a=ARMS.index(name[0])
    k,*ctrl=name.split('-')
    cap=int(k[1:]) if k[1:] else SIZES[a]
    mode=['','Injury','NoPlastic','WrongTarget','DoubleScale'].index(ctrl[0] if ctrl else '')
    return a,cap,mode
def dump(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def table(path,header,rows):
    with open(path,'w',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
def check(*names):
    for name in names:subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
def seal(name,paths):
    with open(name+'.sha256','x') as f:
        subprocess.run(['sha256sum',*paths],stdout=f,check=True)
def unpack(a,data):
    x=np.zeros(72,'f')
    x[indices(a)]=data
    return x
def indices(a):return [i for i in range(70+int(a>=2)) if i not in [33,48,49,50,51,53,55]]
def permit():
    check('initial','layout','training','champion','frozen','unseal')
    g=json.loads(Path('results/champion.json').read_text())
    assert g['passed'] and len(g['arms'])==4
def unseen(seed):
    rng=np.random.default_rng(150000+seed)
    h=np.array([[1.,0],[0,1],[-1.,0],[0,-1]])
    heads=np.vstack([h,(h+np.roll(h,-1,axis=0))/np.sqrt(2)])
    ix=np.r_[rng.permutation(16),16+rng.permutation(16),rng.permutation(32),rng.permutation(32)]
    seq=np.c_[.22*heads[ix//4],2*h[[0,2,1,3]][ix%4]]
    assert all(len(np.unique(s,axis=0))==32 for s in np.split(seq,3))
    return seq
@lru_cache(None)
def inputs(exam):
    if exam:permit()
    seeds=range(8101,8133) if exam else range(7001,7017)
    T=22400 if exam else 9000
    return (np.stack([(unseen if exam else sequence)(s) for s in seeds]),
        np.stack([np.random.default_rng(20000+s).normal(size=(T,12)) for s in seeds]))
def build(name):
    subprocess.run(['bash','build.sh','native',name],check=True)
    return ct.CDLL('./tmp/'+name+'.so')
def run(lib,body,a,cap,mode,genes,exam):
    seq,eps=inputs(exam)
    if not exam:assert body in TRAIN
    n=len(genes);T=eps.shape[1]
    assert n%len(seq)==0 and genes.shape==(n,72) and genes.dtype==np.float32
    if n>len(seq):
        seq=np.tile(seq,(n//len(seq),1,1));eps=np.tile(eps,(n//len(eps),1,1))
    bouts=np.zeros((n,seq.shape[1],16))
    tr=np.zeros((n,T,3) if exam else (1,))
    hashes=np.zeros((n,3 if exam else 2,32),'u1')
    time=np.empty((n,T),'f')
    arr=(genes,seq,eps,bouts,tr,hashes,time)
    assert all(x.flags.c_contiguous for x in arr)
    lib.evaluate(f'raw/{body}.xml'.encode(),n,int(exam),a,cap,mode,*[ct.c_void_p(x.ctypes.data) for x in arr])
    assert np.isfinite(bouts).all() and np.array_equal(seq,bouts[:,:,12:]) and np.isfinite(tr).all()
    assert not bouts[:,:,10].any() and np.all(bouts[:,:,9].sum(1)==(48000 if mode==1 else 0))
    assert np.all((bouts[:,:,6]>=1)&(bouts[:,:,6]<=cap))
    if exam:
        assert np.all(tr[:,16000:,0]==tr[:,15999:16000,0]) and not tr[:,16000:,1].any()
        if mode==2:assert not tr[:,:,1].any()
    return dict(bouts=bouts,trace=tr,sha=hashes,time_us=time)
def select(lib,panel,verify=False):
    scores=np.empty((4,8,2,16,4))
    for a in range(4):
        for i,body in enumerate(TRAIN):
            path=f'raw/selection_{ARMS[a]}_{body}.npz'
            res=run(lib,body,a,SIZES[a],0,panel[a].reshape(8,72).repeat(16,0),False)
            if verify:compare(path,res)
            else:np.savez_compressed(path,**res)
            b=res['bouts']
            u=(b[:,:,0]*b[:,:,11]).sum(1)/9000
            p1=b[:,:16,1].mean(1);p2=b[:,16:,1].mean(1)
            scores[a,:,i]=np.c_[u,p1,p2,u*np.maximum(0,.3*p1+.7*p2)].reshape(8,16,4)
            print(utc(),'selection',a,body,flush=True)
    return scores
def compare(path,data):
    with np.load(path) as old:
        for k in ['sha','bouts','trace']:
            assert old[k].tobytes()==data[k].tobytes(),(path,k)
def freeze():
    check('initial','layout')
    assert not Path('LOCK.md').exists()
    assert len(list(Path('raw').glob('gen??.npz')))==75
    seal('training',['initial.sha256','layout.sha256','study.py','native.cpp','results/evolution.csv','raw/panel.npz',*sorted(Path('raw').glob('gen??.npz'))])
    dat=np.load('raw/panel.npz')
    panel=dat['dna']
    scores=select(build('native'),panel)
    avg=scores.mean((2,3))
    idx=avg[:,:,3].argmax(1)
    table('results/selection.csv','arm index rep gen draw U K_p1 K_p2 fitness chosen',
          ([ARMS[a],j,j//4,*([55+10*(j%4),-1] if j%4<3 else dat['origin'][a,j//4]),*avg[a,j],int(idx[a]==j)] for a,j in np.ndindex(4,8)))
    text=['# 四冠冻结',utc(),'健康选冠各 8 个候选，按两体 16 种子平均适应度。紧凑位点见 ERRATA.md。']
    dna=[]
    paths=[]
    for a,j in enumerate(idx):
        x=panel[a].reshape(8,72)[j,indices(a)]
        assert x.nbytes==252+4*(a>=2)
        path='raw/'+ARMS[a]+'.npz'
        np.savez_compressed(path,payload=x)
        paths.append(path)
        dna.append(unpack(a,x))
        text.append(f'- {ARMS[a]} 候选 {j}，适应度 {avg[a,j,3]:.10f}，{x.nbytes} B，载荷 SHA256 `{hashlib.sha256(x.tobytes()).hexdigest()}`')
    np.savez_compressed('raw/champions.npz',dna=dna,index=idx)
    Path('LOCK.md').write_text('\n\n'.join(text)+'\n')
    seal('champion',paths+['raw/champions.npz'])
    seal('frozen',['LOCK.md','champion.sha256','training.sha256','results/selection.csv',*sorted(Path('raw').glob('selection*.npz'))])
    check('champion','frozen')
    subprocess.run([sys.executable,'-B','gates.py','champion'],check=True)
    # Check compact payloads on all paired validation lives before unsealing.
    lib=build('packed')
    for a,j in enumerate(idx):
        for body in TRAIN:
            rep=run(lib,body,a,SIZES[a],0,np.array(dna)[a:a+1].repeat(16,0),False)
            with np.load(f'raw/selection_{ARMS[a]}_{body}.npz') as saved:
                for key in ['sha','bouts']:
                    assert rep[key].tobytes()==saved[key][16*j:16*j+16].tobytes()
    seal('unseal',['results/champion.json','frozen.sha256'])
def blind(lib,verify=False):
    permit()
    if not verify:
        import shutil
        source=runtime.ROOT.parent/'s2i2_localgate_powergrow'/'raw'/'hex.xml'
        if not source.exists():
            source,=source.parent.glob('*hex*.xml')
        assert not Path('raw/hex.xml').exists()
        shutil.copyfile(source,'raw/hex.xml')
        seal('body',['raw/hex.xml','unseal.sha256'])
    check('body')
    dna=np.load('raw/champions.npz')['dna']
    for body in (*TRAIN,'hex'):
        for name in ALL:
            a,cap,mode=spec(name)
            path=f'raw/blind_{body}_{name}.npz'
            res=run(lib,body,a,cap,mode,dna[a:a+1].repeat(32,0),True)
            if verify:compare(path,res)
            else:np.savez_compressed(path,**res)
            print(utc(),'replay' if verify else 'blind',body,name,flush=True)
if __name__=='__main__':
    freeze()
    blind(build('exam'))

"""Precommitted evaluation table, deterministic exposure and complete state replay."""
import ctypes as ct, json, hashlib, time, re, subprocess, sys, os, tempfile
from pathlib import Path
import numpy as np
from pin import SRC, ROOT, OUT, sha, dump
from pedigree import SEL, read_files, ancestry
T=768
ACTIONS=[
    'Natural-B','Sensory-Zero','Sensory-Permuted-Live','Unicellular-Clamp',
    'Unicell-Evo','NoSynapse-Clamp','NoDiff-Clamp','Plasticity-Off','Random-DNA',
    'NoMod-Clamp','Monochrome-Equalized','Spectrum-Scrambled','Mid-Life-Spectrum-Cycle',
    'Co-relabel','Clear-spectrum-history','No-teaching','NoSynapse-Birth','StopRate-Clamp','MonoRef','LearnRef','LinearRef','LightRef','ShallowRef','ShortRef','Optic-Off','Chem-Off','SingleConeRef']
CAPS=[1,2,4,8,16,32]
JOBS=np.dtype([(k,'i4') for k in ('seed','mode','n','focus','test','cap','orbit')]+[('genome','i1',(4,80))])
KEYS=re.search(r'enum Metrics \{(.*?)CostColumns',(SRC/'trial.cpp').read_text(),re.S).group(1).replace('\n','').replace(' ','').strip(',').split(',')
REPORT=np.dtype([(k,'i8') for k in KEYS]+[('timeline','i4',(17,6))]+
    [(k,'i4',(2048 if k=='cells' else 512,)) for k in ('rates','mature','cells')]+[('prefix','V32'),('final','V32'),('physical','V32'),('midpoint','V32')])
def panels():
    primary=[(i,1 if i in (3,4) else 32) for i in range(len(ACTIONS))]
    return {
        'solo':(1050000000,512,2,1,primary),
        'pvp':(1051000000,512,2,4,primary),
        'orbit':(1052000000,256,1,1,[(i,32) for i in (0,1,2)]),
        'low':(1053000000,256,1,1,[(0,c) for c in CAPS]+[(i,32) for i in range(18,22)]),
        'medium':(1054000000,256,2,1,[(0,c) for c in CAPS]+[(i,32) for i in range(18,22)]),
        'high':(1055000000,256,3,1,[(0,c) for c in CAPS]+[(i,32) for i in range(18,22)]),
        'sparse':(1056000000,256,0,1,[(0,c) for c in CAPS]+[(i,32) for i in range(18,22)])
    }
def manifest():
    return {k:dict(first=w,last=w+n-1,mode=([2,3] if k in ('solo','pvp') else m),players=p,arms=[[ACTIONS[a],c] for a,c in rows])
            for k,(w,n,m,p,rows) in panels().items()}
def chromosomes():
    runs,seconds=read_files()
    # seal.py and the offline pedigree reconstruction already validate every
    # generation. Reconstruct the four finalist rows of each island directly.
    batches=[]
    for run in runs:
        idx=np.argsort(-run['totals'][-1,:,:,0],axis=1,kind='stable')[:,:4]
        batches.append(np.take_along_axis(run['pop'][-1],idx[:,:,None],axis=1))
    finalist=np.concatenate(batches,axis=1)
    return np.fromfile(SEL/"DNA_B.bin","i1"),np.fromfile(SEL/"DNA_Unicell.bin","i1"),finalist[0].view('i1')
def design(testing=False):
    if testing:
        gene=np.random.default_rng(101).integers(-80,80,size=80,dtype='i1')
        solo=gene; others=np.tile(gene,(32,1))
    else:
        gene,solo,others=chromosomes()
    all_jobs=[];offset=0
    for panel,(base,n,mode,players,arms) in panels().items():
        if testing:
            base=1000690000+offset;n=16
        group=np.zeros((len(arms),n),JOBS)
        for j in range(n):
            key=base+j
            seat=j%players
            random=np.random.Generator(np.random.PCG64(key))
            ex=random.choice(32,size=players-1,replace=False)
            init=random.integers(-64,64,80,dtype='i1')
            for z,(arm,cap) in enumerate(arms):
                r=group[z,j];r['seed']=key;r['n']=players;r['focus']=seat;r['mode']=mode+(j%2 if panel in ('solo','pvp') else 0)
                r['test']=arm;r['cap']=cap;r['orbit']=int(panel=='orbit')
                r['genome'][seat]=init if arm==8 else (solo if arm==4 else gene)
                for k in range(players-1):r['genome'][(seat+1+k)%players]=others[ex[k]]
        offset+=group.size
        all_jobs.append(group.ravel())
    return np.concatenate(all_jobs)
def split(raw):
    start=0;tables={}
    for k,(_,n,_,_,a) in panels().items():
        end=start+n*len(a)
        tables[k]=raw[start:end].reshape((len(a),n))
        start=end
    assert start==len(raw)
    return tables
def lib_at(directory):
    out=Path(directory)/"read.so"
    subprocess.run(["g++","-std=c++17","-O3","-fno-fast-math","-ffp-contract=off","-march=native","-fopenmp",
                    "-fPIC","-Wno-deprecated-declarations","-shared",str(SRC/"trial.cpp"),"-lcrypto","-o",out],check=True)
    lib=ct.CDLL(str(out))
    sizes=(ct.c_int*7)()
    lib.sizes(sizes)
    assert list(sizes)==[JOBS.itemsize,REPORT.itemsize,80,len(KEYS),8512,264,12],list(sizes)
    return lib
def ptr(a):return ct.c_void_p(a.ctypes.data)
def experiment(lib,jobs,workers=16):
    raw=np.zeros(len(jobs),REPORT)
    actual=lib.examine(ptr(jobs),ptr(raw),len(jobs),workers)
    assert actual==workers
    return raw
def audit(raw):
    assert np.all(raw['R']==np.maximum(raw['energy']-41000,0))
    assert np.all((raw['energy']>0)==raw['alive'])
    assert np.all((raw['steps']==768)|(raw['alive']==0))
    assert np.all(raw['count']==1+raw['births']-raw['deaths'])
    assert np.all(raw['links']==raw['formed']-raw['lost'])
    assert np.all(raw['charge']==raw['assembly'])
    assert np.all(raw['peak']<=32) and np.all(raw['peak']>=1)
    s=raw['alive'].astype(bool)
    gross=41000+raw['soft_heat']+12000*raw['hard']-12000*raw['acid']+380*raw['sweet']-550*raw['sour']-raw['scald']
    assert np.all((gross-raw['hurt']-raw['rent']-raw['motor']-51*raw['steps'])[s]==raw['energy'][s])
    tables=split(raw)
    for panel in ('solo','pvp','orbit'):
        v=tables[panel]
        for k in (1,2):assert np.all(v['prefix'][0]==v['prefix'][k])
        if panel!='orbit':
            assert not v[[3,4]]['births'].any() and not v[5]['suffix_signal'].any()
            assert np.all(v['prefix'][0]==v['prefix'][5])
            assert not v[16]['signals'].any()
            assert not v[16]['ca_delivered'].any() and not v[5]['ca_suffix'].any()
            assert not v[[3,4]]['ca_delivered'].any()
            assert np.array_equal(v[0]['ca_delivered']-v[0]['ca_suffix'],v[5]['ca_delivered'])
            assert np.array_equal(v['signals'][0]-v['suffix_signal'][0],v['signals'][5])
            assert np.all(v['physical'][0]==v['physical'][13])
            singleton=v[0]['births']==0
            assert np.all(v['final'][0,singleton]==v['final'][6,singleton])
            assert np.all(v['midpoint'][0]==v['midpoint'][12])
    for panel in ('low','medium','high','sparse'):
        v=tables[panel]
        assert np.all(v['peak'][:6]<=np.asarray(CAPS)[:,None])
    return dict(lives=len(raw),ticks=int(raw['steps'].sum()),data_bytes=raw.nbytes,
        trajectory_sha256=hashlib.sha256(raw['final'].tobytes()).hexdigest(),
        prefix_pairs=3*512*2+2*256,zero_drift_relabels=2*512)
def bytehash(a):return hashlib.sha256(a.tobytes()).hexdigest()
def run(label,directory):
    check=label=='test'
    first=label=='primary'
    lib=lib_at(directory)
    if not check:
        from seal import verify_lock
        f=verify_lock()
        if first:
            dump(OUT/"HOLDOUT_STARTED.json",dict(utc=time.time(),frozen=sha(OUT/"FROZEN.json")),True)
        assert json.loads((OUT/"HOLDOUT_STARTED.json").read_text())['frozen']==sha(OUT/"FROZEN.json")
    jobs=design(check)
    t=time.time();begin=time.perf_counter()
    workers=24 if label=="offline" else 16
    raw=experiment(lib,jobs,workers)
    duration=time.perf_counter()-begin
    meta=dict(threads=workers,program=label,pid=os.getpid(),utc=t,seconds=duration,jobs=bytehash(jobs),
              tape=bytehash(raw))
    if check:
        n=16
        v=raw[:n*len(ACTIONS)].reshape(len(ACTIONS),n)
        assert (v['physical'][0]==v['physical'][13]).all()
        assert (raw['R']==np.maximum(raw['energy']-41000,0)).all()
        live=raw['alive']>0
        gross=41000+raw['soft_heat']+12000*raw['hard']-12000*raw['acid']+380*raw['sweet']-550*raw['sour']-raw['scald']
        assert ((gross-raw['hurt']-raw['rent']-raw['motor']-51*raw['steps'])[live]==raw['energy'][live]).all()
    if not check:
        path=OUT/'ledger.bin'
        if first:
            with path.open("xb") as file:file.write(raw.tobytes())
        assert path.read_bytes()==raw.tobytes()
        meta.update(audit(raw),different_bytes=0)
        if label!='offline':dump(OUT/f"{label}.json",meta,True)
    print(json.dumps(meta),flush=True)
if __name__=="__main__":
    assert sys.argv[1] in ("test","primary","replay1","replay2","offline")
    with tempfile.TemporaryDirectory() as tmp:run(sys.argv[1],tmp)

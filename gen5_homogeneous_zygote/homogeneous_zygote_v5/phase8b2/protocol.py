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
    'NoModulation','Co-relabel','Misregistered','Sign-flip','No-light','No-chemistry',
    'Late-spectrum','Birth-spectrum','No-net-teaching','Clear-afferent','Misregistered-off',
    'Sign-flip-off','No-distal','Chemical-only']
CAPS=[1,4,8,16,32]
JOBS=np.dtype([(k,'i4') for k in ('seed','mode','n','focus','test','cap','orbit')]+[('genome','i1',(4,80))])
KEYS=re.search(r'enum Metrics \{(.*?)CostColumns',(SRC/'trial.cpp').read_text(),re.S).group(1).replace('\n','').replace(' ','').strip(',').split(',')
NAMES='x y vx vy ux uy e n edges soft hard acid total source_x source_y'.split()
MICRO=np.dtype([(k,'i4') for k in NAMES]+[(k,'i4',s) for k,s in
    [('objects',(42,4)),('others',(4,2)),('stones',(9,3)),('state',(32,3)),
     ('arcs',(32,6)),('fields',(8,8)),('act',(8,))]])
REPORT=np.dtype([(k,'i8') for k in KEYS]+[('timeline','i4',(17,6))]+
    [(k,'i4',(256,)) for k in ('rates','mature','cells')]+[('prefix','V32'),('final','V32')])
def panels():
    primary=[(i,1 if i in (3,4) else 32) for i in range(len(ACTIONS))]
    return {
        'solo':(50000000,512,2,1,primary),
        'pvp':(51000000,512,2,4,primary),
        'orbit':(52000000,256,1,1,[(i,32) for i in (0,1,2,13,14,22)]),
        'low':(53000000,256,1,1,[(0,c) for c in CAPS]),
        'medium':(54000000,256,2,1,[(0,c) for c in CAPS]),
        'high':(55000000,256,3,1,[(0,c) for c in CAPS]),
        'sparse':(56000000,256,0,1,[(0,32)])
    }
def manifest():
    return {k:dict(first=w,last=w+n-1,mode=m,players=p,arms=[[ACTIONS[a],c] for a,c in rows])
            for k,(w,n,m,p,rows) in panels().items()}
def chromosomes():
    runs,seconds=read_files()
    finalist,_=ancestry(runs)
    return np.fromfile(SEL/"DNA_B.bin","i1"),np.fromfile(SEL/"DNA_Unicell.bin","i1"),finalist[0].view('i1')
def design(testing=False):
    if testing:
        gene=np.random.default_rng(101).integers(-80,80,size=80,dtype='i1')
        solo=gene; others=np.tile(gene,(32,1))
    else:
        gene,solo,others=chromosomes()
    all_jobs=[];micro={};offset=0
    for panel,(base,n,mode,players,arms) in panels().items():
        if testing:
            base=690000+offset;n=6
        group=np.zeros((len(arms),n),JOBS)
        for j in range(n):
            key=base+j
            seat=j%players
            random=np.random.Generator(np.random.PCG64(key))
            ex=random.choice(32,size=players-1,replace=False)
            init=random.integers(-64,64,80,dtype='i1')
            for z,(arm,cap) in enumerate(arms):
                r=group[z,j];r['seed']=key;r['n']=players;r['focus']=seat;r['mode']=mode
                r['test']=arm;r['cap']=cap;r['orbit']=int(panel=='orbit')
                r['genome'][seat]=init if arm==8 else (solo if arm==4 else gene)
                for k in range(players-1):r['genome'][(seat+1+k)%players]=others[ex[k]]
                if j==0 and ((arm in (0,1,2,4,7,8) and panel in ('solo','pvp','orbit')) or (arm==0 and cap==32)):
                    micro[f'{panel}/{ACTIONS[arm]}']=offset+z*n+j
        offset+=group.size
        all_jobs.append(group.ravel())
    return np.concatenate(all_jobs),micro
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
    assert list(sizes)==[JOBS.itemsize,REPORT.itemsize,MICRO.itemsize,len(KEYS),7464,232,12],list(sizes)
    return lib
def ptr(a):return ct.c_void_p(a.ctypes.data)
def experiment(lib,jobs,selection):
    raw=np.zeros(len(jobs),REPORT)
    frames=np.zeros((len(selection),T),MICRO)
    picks=np.full(len(jobs),-1,'i4')
    for j,i in enumerate(selection.values()):picks[i]=j
    actual=lib.examine(ptr(jobs),ptr(raw),len(jobs),ptr(frames),ptr(picks))
    assert actual==16
    return raw,frames
def audit(raw):
    assert np.all(raw['R']==np.maximum(raw['energy']-56400,0))
    assert np.all((raw['energy']>0)==raw['alive'])
    assert np.all((raw['steps']==768)|(raw['alive']==0))
    assert np.all(raw['count']==1+raw['births']-raw['deaths'])
    assert np.all(raw['links']==raw['formed']-raw['lost'])
    assert np.all(raw['charge']==raw['births']*340+raw['formed']*24)
    assert np.all(raw['peak']<=32) and np.all(raw['peak']>=1)
    s=raw['alive'].astype(bool)
    gross=56400+4250*raw['soft']+55250*raw['hard']-8500*raw['acid']
    assert np.all((gross-raw['hurt']-raw['rent']-raw['motor']-84*raw['steps'])[s]==raw['energy'][s])
    tables=split(raw)
    for panel in ('solo','pvp','orbit'):
        v=tables[panel]
        for k in (1,2):assert np.all(v['prefix'][0]==v['prefix'][k])
        if panel!='orbit':
            assert not v[[3,4]]['births'].any() and not v[5]['formed'].any()
            assert np.all(v['R'][0]==v['R'][10])
            assert np.all(v['R'][0]==v['R'][16])
    for panel in ('low','medium','high'):
        v=tables[panel]
        assert np.all(v['peak']<=np.asarray(CAPS)[:,None])
    return dict(lives=len(raw),ticks=int(raw['steps'].sum()),data_bytes=raw.nbytes,
        trajectory_sha256=hashlib.sha256(raw['final'].tobytes()).hexdigest(),
        prefix_pairs=2*(512*2+256),zero_drift_relabels=2*512)
def bytehash(a):return hashlib.sha256(a.tobytes()).hexdigest()
def run(label,directory):
    check=label=='test'
    first=label=='primary'
    lib=lib_at(directory)
    if not check:
        from seal import verify_lock
        f=verify_lock()
        if first:
            dump(OUT/"PRIMARY_STARTED.json",dict(utc=time.time(),frozen=sha(OUT/"FROZEN.json")),True)
        assert json.loads((OUT/"PRIMARY_STARTED.json").read_text())['frozen']==sha(OUT/"FROZEN.json")
    jobs,picks=design(check)
    t=time.time()
    raw,frames=experiment(lib,jobs,picks)
    duration=time.time()-t
    meta=dict(threads=16,program=label,pid=os.getpid(),utc=t,seconds=duration,jobs=bytehash(jobs),
              tape=bytehash(raw),frames=bytehash(frames),picks=picks)
    if not check:
        for obj,name in [(raw,"ledger.bin"),(frames,"frames.bin")]:
            path=OUT/name
            if first:
                with path.open("xb") as file:file.write(obj.tobytes())
            assert path.read_bytes()==obj.tobytes(),name
        meta.update(audit(raw),different_bytes=0)
        if label!='offline':dump(OUT/f"{label}.json",meta,True)
    print(json.dumps(meta),flush=True)
if __name__=="__main__":
    assert sys.argv[1] in ("test","primary","replay1","replay2","offline")
    with tempfile.TemporaryDirectory() as tmp:run(sys.argv[1],tmp)

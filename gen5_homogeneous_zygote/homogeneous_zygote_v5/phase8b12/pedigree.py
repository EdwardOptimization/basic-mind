"""Freeze only DNA. Reconstruct every maternal/paternal draw and the calibration race."""
from evolve import *
from pin import OUT, SRC, dump, sha
import subprocess, tempfile, sys

SEL=OUT/"selection"


def equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


from functools import lru_cache
@lru_cache(maxsize=1)
def read_files():
    for path,h in json.loads((SEL/"INPUTS.json").read_text()).items():
        assert sha((OUT if path in ("EVAL_PLAN.md","SELECTION.md","fixtures.json") else SRC)/path)==h
    a,b=[json.loads((SEL/d/"receipt.json").read_text()) for d in ["local","cloud"]]
    assert a["sites"]==[0,1,2,3,4] and b["sites"]==[4,5,6,7]
    assert a['probe']['delta']==b['probe']['delta']==0
    assert a['probe']['pool_sha256']==b['probe']['pool_sha256'] and a['probe']['sha256']==b['probe']['sha256'] and a["probe"]["count"]==4096
    overlap=min(a["utc_end"],b["utc_end"])-max(a["utc_start"],b["utc_start"])
    assert overlap>0
    runs=[]
    for i in range(SITES):
        with np.load(SEL/("local" if i<=4 else "cloud")/f"island_{i}.npz",allow_pickle=False) as f:
            runs.append(dict(f))
            if i>4:assert digest(runs[-1]["pop"].tobytes())==str(runs[-1]["pop_hash"])
        if i==4:
            with np.load(SEL/"cloud"/"island_4.npz",allow_pickle=False) as ref:
                assert digest(ref["pop"].tobytes())==str(ref["pop_hash"])
                for field in FIELDS:
                    equal(ref[field],runs[-1][field])
    return runs,overlap


def ancestry(runs):
    chosen=[]; catalogue=[]
    for i,run in enumerate(runs):
        p=np.stack([start(i)]*2)
        for gen in range(GENS):
            equal(p,run["pop"][gen])
            R=run['totals'][gen]
            assert np.all(R[:, :, 0]>=0) and np.all(R[:, :, 1]<=768*WORLDS)
            if gen+1<GENS:
                p=generation(p,R,gen,i)
        rank=np.argsort(-R[:,:,0],axis=1,kind="stable")[:,:4]
        chosen.append(np.take_along_axis(p,rank[:,:,None],axis=1))
        catalogue.append(rank)
    return np.concatenate(chosen,axis=1),np.concatenate(catalogue,axis=1)


def sample_overlap(runs,lib,collect=None):
    chosen=list(range(0,GENS,32))+[GENS-1]
    steps=0
    observed=[]
    for g in chosen:
        p=runs[4]["pop"][g]
        ge,ar,rank=prepare([p],[4],g)
        ge=np.ascontiguousarray(ge.reshape(2,WORLDS,POP,80)[:,:8]).reshape(-1,80)
        ar=np.ascontiguousarray(ar.reshape(2,WORLDS,POP//4,4)[:,:8]).reshape(-1,4)
        raw=trial(lib,"cpu",ge,ar).reshape(2,8,POP,len(STATS))
        t=np.take_along_axis(raw,rank[0][None,:8,:,None],axis=2)
        h=np.array([np.frombuffer(hashlib.sha256(row.tobytes()).digest(),np.uint8) for row in t])
        equal(h,runs[4]["samples"][g])
        if collect is not None:collect.append(t)
        steps+=int(t[:,:,:,1].sum())
        observed.append(t.reshape(2,-1,len(STATS)))
    bins={}
    for name,v in zip(["Natural-B","Unicell-Evo"],np.concatenate(observed,axis=1)):
        bins[name]=dict(lives=len(v),max_energy=int(v[:,10].max()),shell_hist=np.bincount(v[:,3]).tolist(),
            positive=int(sum(v[:,0]>0)),survivors=int(sum(v[:,10]>0)),max_shells=int(v[:,3].max()),
            broken_after_open=int(sum((v[:,3]>0)&(v[:,10]==0))),one_or_more_acid=int(sum(v[:,8]>0)),
            with_division=int(sum(v[:,4]>0)),with_eight_terminal_cells=int(sum(v[:,6]>=8)),
            with_open_and_division=int(sum((v[:,4]>0)&(v[:,3]>0))))
    return dict(observed=bins,generations=chosen,site=4,worlds=8,steps=steps,births=len(chosen)*8*POP*2,delta_bytes=0)


def hostlib(folder):
    tag=Path(folder)/"cpu.so"
    subprocess.run(["g++","-O3","-march=native","-std=c++17","-fopenmp","-fPIC","-shared",SRC/"cpu.cpp","-o",tag],check=True)
    return ct.CDLL(str(tag))


def finalize(folder, freeze=False, full=False):
    runs,overlap=read_files()
    pop,idx=ancestry(runs)
    lib=hostlib(folder)
    tic=time.monotonic()
    ge,ar,ranking=prepare([pop],[0],GENS)
    runs_cpu=trial(lib,"cpu",ge,ar).reshape(2,512,32,len(STATS))
    ordered=np.take_along_axis(runs_cpu,ranking[0][None,:,:,None],axis=2)
    out=ordered.sum(1,dtype=np.int64)[None,:,:,:]
    h=np.array([[np.frombuffer(hashlib.sha256(v.tobytes()).digest(),np.uint8) for v in ordered]])
    t_runoff=time.monotonic()-tic
    if freeze:
        tag=Path(folder)/"final.so"
        subprocess.run(["nvcc","-std=c++17","-O3","-arch=sm_120","-Xcompiler=-fPIC,-fopenmp","--shared",SRC/"batch.cu","-o",tag],check=True)
        gpu,hh=assess(ct.CDLL(str(tag)),"evaluate",[pop],[0],GENS)
        equal(out,gpu);equal(h,hh)
    wins=np.argmax(out[0,:,:,0],axis=1)
    files=["DNA_B.bin","DNA_Unicell.bin"]
    receipt=dict(cohorts=SITES,overlap_generations=2*GENS,parallel_seconds=overlap,
                 selection_births=SITES*2*POP*WORLDS*GENS,runoff_births=2*32*512,
                 actual_steps_per_treatment=sum(r["totals"][:,:,:,1].sum(axis=(0,2)) for r in runs).tolist(),
                 runoff_steps_per_treatment=out[0,:,:,1].sum(1).tolist(),ledger_columns=STATS,
                 overlap_births=2*POP*WORLDS*GENS,runoff_hashes=h.tolist(),
                 candidate_rows=idx.tolist(),runoff_ledger=out[0].tolist(),winners={})
    for u,name in enumerate(files):
        j=int(wins[u]); dna=pop[u,j].tobytes()
        receipt["winners"][name]=dict(index=j,site=j//4,row=int(idx[u,j]),sum_R=int(out[0,u,j,0]),
                                     sha256=digest(dna),bytes=len(dna))
        path=SEL/name
        if freeze:
            with path.open("xb") as f: f.write(dna)
            path.chmod(0o444)
        assert path.read_bytes()==dna
    if freeze: dump(SEL/"GENOMES.json",receipt,True)
    assert json.loads((SEL/"GENOMES.json").read_text())==receipt
    if full:
        tic=time.monotonic()
        expanded=[]
        result=sample_overlap(runs,lib,expanded)
        t_can=time.monotonic()-tic
        print("CPU: canary",t_can,"runoff",t_runoff,"total",t_can+t_runoff,flush=True)
        slices=OUT/'selection_slices.npz'
        if freeze:
            with slices.open('xb') as f:np.savez_compressed(f,canary=np.stack(expanded),runoff=ordered)
        with np.load(slices,allow_pickle=False) as val:
            equal(val['canary'],np.stack(expanded)); equal(val['runoff'],ordered)
        if freeze:dump(SEL/"TIMING.json",dict(canary_seconds=t_can,runoff_seconds=t_runoff),True)
        if freeze:dump(SEL/"CANARY.json",result,True)
        assert json.loads((SEL/"CANARY.json").read_text())==result
        print(result,flush=True)
    print("pair overlap both lines",overlap,"seconds",receipt["winners"],flush=True)
    return receipt


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        finalize(tmp,"--freeze" in sys.argv,"--full" in sys.argv)

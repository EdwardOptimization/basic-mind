"""Freeze only DNA. Reconstruct every maternal/paternal draw and the calibration race."""
from evolve import *
from pin import OUT, SRC, dump, sha
import subprocess, tempfile, sys

SEL=OUT/"selection"


def equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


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
        if i==4:
            with np.load(SEL/"cloud"/"island_4.npz",allow_pickle=False) as ref:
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


def replay_all(runs, lib):
    import time
    t=time.time()
    steps=0
    for g in range(GENS):
        sites=list(range(SITES)) if g in (0,GENS-1) else [4]
        p=[runs[i]["pop"][g] for i in sites]
        out,hh=assess(lib,"cpu",p,sites,g)
        steps+=int(out[:,:,:,1].sum())
        for j,i in enumerate(sites):
            equal(out[j],runs[i]["totals"][g])
            equal(hh[j],runs[i]["ledgers"][g])
        if g%16==0:
            print("CPU canary generation",g,"steps",steps,"elapsed",time.time()-t,flush=True)
    return dict(generations=GENS,site=4,all_island_generations=[0,GENS-1],steps=steps,
                births=(GENS+2*(SITES-1))*POP*WORLDS*2,delta_bytes=0)


def hostlib(folder):
    tag=Path(folder)/"cpu.so"
    subprocess.run(["g++","-O3","-march=native","-std=c++17","-fopenmp","-fPIC","-shared",SRC/"cpu.cpp","-o",tag],check=True)
    return ct.CDLL(str(tag))


def finalize(folder, freeze=False, full=False):
    runs,overlap=read_files()
    pop,idx=ancestry(runs)
    lib=hostlib(folder)
    out,h=assess(lib,"cpu",[pop],[0],GENS)
    if freeze:
        tag=Path(folder)/"final.so"
        subprocess.run(["nvcc","-std=c++17","-O3","-arch=sm_120","-Xcompiler=-fPIC,-fopenmp","--shared",SRC/"batch.cu","-o",tag],check=True)
        gpu,hh=assess(ct.CDLL(str(tag)),"evaluate",[pop],[0],GENS)
        equal(out,gpu);equal(h,hh)
    wins=np.argmax(out[0,:,:,0],axis=1)
    files=["DNA_B.bin","DNA_Unicell.bin"]
    receipt=dict(cohorts=SITES,overlap_generations=2*GENS,parallel_seconds=overlap,
                 selection_births=SITES*2*POP*WORLDS*GENS,runoff_births=2*32*1024,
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
        result=replay_all(runs,lib)
        if freeze:dump(SEL/"CANARY.json",result,True)
        assert json.loads((SEL/"CANARY.json").read_text())==result
        print(result,flush=True)
    print("pair overlap both lines",overlap,"seconds",receipt["winners"],flush=True)
    return receipt


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        finalize(tmp,"--freeze" in sys.argv,"--full" in sys.argv)

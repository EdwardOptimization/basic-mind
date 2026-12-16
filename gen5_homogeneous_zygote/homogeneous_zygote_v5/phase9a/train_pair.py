"""Explicit two-machine launch. The remote kernel is reused; only a fresh /content subfolder is used."""
from pathlib import Path
import hashlib, json, os, subprocess, time, tempfile, tarfile, sys, shutil
from pin import SRC,OUT,sha,dump
CB="/home/quyaonan/.local/bin/colab"
SESSION="bm-cell-a100"
FILES=["kernel.hpp","terminal.hpp","contacts.hpp","conduit.hpp","world2d.hpp","base.hpp","match.hpp","batch.cu","probe.py","evolve.py","cpu.cpp","train_pair.py","poisson.inc"]
BUILD=["nvcc","-std=c++17","-O3","-Xptxas=-v","-arch=sm_120","-Xcompiler=-fPIC,-fopenmp","--shared","batch.cu","-o"]


def main(tmp):
    from protocol import check
    assert (OUT/"PRIMARY_STARTED.json").is_file()
    check()
    work=OUT/"selection"
    work.mkdir(exist_ok=False)
    here=work/"local"
    meta={p:sha(SRC/p) for p in FILES}
    meta["EVAL_PLAN.md"]=sha(OUT/"EVAL_PLAN.md")
    digest=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    meta['FROZEN.json']=sha(OUT/'FROZEN.json')
    meta['fixtures.json']=sha(OUT/'fixtures.json')
    dump(work/"INPUTS.json",meta,True)
    dest="/content/tide9a_"+digest[:14]
    print("input",digest,"remote",dest,flush=True)
    def log(name):return open(OUT/"logs"/name,"x")
    def colab(cmd, *args):return [CB,cmd,"-s",SESSION,*map(str,args)]
    def run(*args): subprocess.run(args,check=True,cwd=SRC)
    run(CB,"sessions")
    with tarfile.open(tmp/"src.tgz","w:gz") as ar:
        for p in FILES:ar.add(SRC/p,arcname=p)
    import base64
    (tmp/"prepare.py").write_text(f"""
def prepare_9a():
    from pathlib import Path
    import tarfile, subprocess, hashlib, sys
    root=Path({dest!r})
    root.mkdir(exist_ok=False)
    import base64
    Path(str(root)+".tgz").write_bytes(base64.b64decode({base64.b64encode((tmp/"src.tgz").read_bytes())!r}))
    with tarfile.open(str(root)+'.tgz') as z:
        z.extractall(root,filter='data')
    for k,h in {meta!r}.items():
        if k in {FILES!r}: assert hashlib.sha256((root/k).read_bytes()).hexdigest()==h
    for cmd in [['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],
                ['nvcc','--version'], {str(BUILD).replace('sm_120','sm_80')}+['batch.so'],
                ['python3','-B','probe.py','./batch.so','4096']]:
        p=subprocess.run(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(p.stdout,flush=True)
        p.check_returncode()
    print('PREPARED9A')
prepare_9a()
""")
    with log("a100_compile.log") as f:
        subprocess.run(colab("exec","--timeout",300,"-f",tmp/"prepare.py"),stdout=f,stderr=subprocess.STDOUT,check=True)
    assert "PREPARED9A" in (OUT/"logs/a100_compile.log").read_text()
    with log("local_compile.log") as f:
        for cmd in [["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv"],
                    ["nvcc","--version"],BUILD+[str(tmp/"gpu.so")]]:
            subprocess.run(cmd,cwd=SRC,stdout=f,stderr=subprocess.STDOUT,check=True)
    (tmp/"cloud.py").write_text(f"""
def islands_9a():
    import subprocess, os, tarfile
    from pathlib import Path
    root=Path({dest!r})
    cmd=['python3','-B','-u','evolve.py','3,4','cloud','./batch.so']
    with subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                          env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')) as p:
        for line in p.stdout:print(line,flush=True,end='')
        assert p.wait()==0
    import numpy as np, hashlib
    for file in (root/'cloud').glob('*.npz'):
        with np.load(file,allow_pickle=False) as data: x=dict(data)
        fp=hashlib.sha256(x.pop('pop').tobytes()).hexdigest()
        z=x.pop('totals')
        assert np.all(z==z.astype(np.int32))
        np.savez_compressed(file,pop_hash=fp,totals=z.astype(np.int32),**x)
    print('RESULT9A')
islands_9a()
""")
    with log("a100_evolution.log") as gpu1,log("local_evolution.log") as gpu0:
        cloud=subprocess.Popen(colab("exec","--timeout",1800,"-f",tmp/"cloud.py"),stdout=gpu1,stderr=subprocess.STDOUT)
        local=subprocess.Popen([sys.executable,"-B","-u","evolve.py","1,2,4",here,tmp/"gpu.so"],cwd=SRC,stdout=gpu0,stderr=subprocess.STDOUT)
        print("parallel launch",time.time(),local.pid,cloud.pid,flush=True)
        with log("scalar.log") as stream:
            worker=subprocess.Popen([sys.executable,"-B","-u","scalar.py",str(tmp/"gpu.so")],cwd=SRC,stdout=stream,stderr=subprocess.STDOUT)
            status=local.wait(),cloud.wait()
            assert worker.wait()==0
        
        print("completion",time.time(),status,flush=True)
        assert status==(0,0)
    assert "RESULT9A" in (OUT/"logs/a100_evolution.log").read_text()
    import concurrent.futures, numpy as np
    from evolve import start,generation,GENS
    there=work/'cloud'
    there.mkdir()
    def get(name):
        for attempt in range(3):
            ret=subprocess.run(colab('download',dest+'/cloud/'+name,tmp/name))
            if ret.returncode==0:return
        raise RuntimeError(name)
    with concurrent.futures.ThreadPoolExecutor(4) as executor:
        list(executor.map(get,['receipt.json']+[f'island_{i}.npz' for i in (3,4)]))
    shutil.copyfile(tmp/'receipt.json',there/'receipt.json')
    for i in (3,4):
        name=f'island_{i}.npz'
        with np.load(tmp/name,allow_pickle=False) as data: x=dict(data)
        x['totals']=x['totals'].astype(np.int64)
        pop=[np.stack([start(i)]*3)]
        for gen in range(GENS-1):pop.append(generation(pop[-1],x['totals'][gen],gen,i))
        x['pop']=np.array(pop)
        assert hashlib.sha256(x['pop'].tobytes()).hexdigest()==str(x['pop_hash'])
        np.savez_compressed(there/name,**x)
    run(CB,"status","-s",SESSION)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="tide9a_") as workdir:
        main(Path(workdir))

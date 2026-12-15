"""Explicit two-machine launch. The remote kernel is reused; only a fresh /content subfolder is used."""
from pathlib import Path
import hashlib, json, os, subprocess, time, tempfile, tarfile, sys, shutil
from pin import SRC,OUT,sha,dump
CB="/home/quyaonan/.local/bin/colab"
SESSION="bm-cell-a100"
FILES=["kernel.hpp","world2d.hpp","base.hpp","match.hpp","batch.cu","probe.py","evolve.py","cpu.cpp","train_pair.py"]
BUILD=["nvcc","-std=c++17","-O3","-Xptxas=-v","-arch=sm_120","-Xcompiler=-fPIC,-fopenmp","--shared","batch.cu","-o"]


def main(tmp):
    from fixtures import check
    check()
    work=OUT/"selection"
    work.mkdir(exist_ok=False)
    here=work/"local"
    meta={p:sha(SRC/p) for p in FILES}
    meta["EVAL_PLAN.md"]=sha(OUT/"EVAL_PLAN.md")
    digest=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    meta['SELECTION.md']=sha(OUT/'SELECTION.md')
    meta['fixtures.json']=sha(OUT/'fixtures.json')
    dump(work/"INPUTS.json",meta,True)
    dest="/content/tide8b2_"+digest[:14]
    print("input",digest,"remote",dest,flush=True)
    def log(name):return open(OUT/"logs"/name,"x")
    def colab(cmd, *args):return [CB,cmd,"-s",SESSION,*map(str,args)]
    def run(*args): subprocess.run(args,check=True,cwd=SRC)
    run(CB,"sessions")
    with tarfile.open(tmp/"src.tgz","w:gz") as ar:
        for p in FILES:ar.add(SRC/p,arcname=p)
    run(*colab("upload",tmp/"src.tgz",dest+".tgz"))
    (tmp/"prepare.py").write_text(f"""
def prepare_8b():
    from pathlib import Path
    import tarfile, subprocess, hashlib, sys
    root=Path({dest!r})
    root.mkdir(exist_ok=False)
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
    print('PREPARED8B2')
prepare_8b()
""")
    with log("a100_compile.log") as f:
        subprocess.run(colab("exec","--timeout",300,"-f",tmp/"prepare.py"),stdout=f,stderr=subprocess.STDOUT,check=True)
    assert "PREPARED8B2" in (OUT/"logs/a100_compile.log").read_text()
    with log("local_compile.log") as f:
        for cmd in [["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv"],
                    ["nvcc","--version"],BUILD+[str(tmp/"gpu.so")]]:
            subprocess.run(cmd,cwd=SRC,stdout=f,stderr=subprocess.STDOUT,check=True)
    (tmp/"cloud.py").write_text(f"""
def islands_8b():
    import subprocess, os, tarfile
    from pathlib import Path
    root=Path({dest!r})
    cmd=['python3','-B','-u','evolve.py','4,5,6,7','cloud','./batch.so']
    with subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                          env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')) as p:
        for line in p.stdout:print(line,flush=True,end='')
        assert p.wait()==0
    with tarfile.open(str(root)+'_result.tar','w') as z:z.add(root/'cloud',arcname='cloud')
    print('RESULT8B2')
islands_8b()
""")
    with log("a100_evolution.log") as gpu1,log("local_evolution.log") as gpu0:
        cloud=subprocess.Popen(colab("exec","--timeout",1800,"-f",tmp/"cloud.py"),stdout=gpu1,stderr=subprocess.STDOUT)
        local=subprocess.Popen([sys.executable,"-B","-u","evolve.py","0,1,2,3,4",here,tmp/"gpu.so"],cwd=SRC,stdout=gpu0,stderr=subprocess.STDOUT)
        print("parallel launch",time.time(),local.pid,cloud.pid,flush=True)
        status=local.wait(),cloud.wait()
        print("completion",time.time(),status,flush=True)
        assert status==(0,0)
    assert "RESULT8B2" in (OUT/"logs/a100_evolution.log").read_text()
    run(*colab("download",dest+"_result.tar",tmp/"remote.tar"))
    with tarfile.open(tmp/"remote.tar") as ar:
        ar.extractall(work,filter="data")
    run(CB,"status","-s",SESSION)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="tide82_") as workdir:
        main(Path(workdir))

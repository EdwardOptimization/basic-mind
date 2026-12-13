"""Run a field worker in an isolated process. It has no authority over the GPU lease."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

def execute_remote(job,script):
    base=Path("/content")/job
    base.mkdir(exist_ok=False)
    with tarfile.open(base.with_suffix(".tgz")) as tar:
        tar.extractall(base,filter="data")
    (base/"fields").mkdir()
    run=[sys.executable,"-B",script,".","request.json","cuda","1"]
    with (base/"worker.log").open("w") as log:
        subprocess.run(run,cwd=base,stdout=log,stderr=subprocess.STDOUT,check=True)
    files=sorted((base/"fields").glob("*.npz"))
    assert len(files)==len(json.loads((base/"request.json").read_text()))
    out=base.with_name(job+"_out.tgz")
    with tarfile.open(out,"w:gz") as tar:
        for p in files+[base/"worker.log"]:
            tar.add(p,arcname=str(p.relative_to(base)))
    digest=hashlib.sha256(out.read_bytes()).hexdigest()
    (base/"complete.json").write_text(json.dumps({"count":len(files),"sha256":digest}))
    print("WORKER_SHA",digest,len(files),flush=True)

execute_remote(JOB,SCRIPT)

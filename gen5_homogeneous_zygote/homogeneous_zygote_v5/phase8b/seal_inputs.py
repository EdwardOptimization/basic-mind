"""One-shot assay and two fresh-process replays. Never trains a model."""
from pathlib import Path
import hashlib, subprocess, os, tempfile, time, json, sys, re, shutil
from pin import SRC, ROOT, OUT, sha, dump
from build import build
from ast_gate import audit
from pedigree import read_files, ancestry
from datetime import datetime, timezone

F=OUT/"FROZEN.json"
MARK=OUT/"PRIMARY_STARTED.json"
SEL=OUT/"selection"
PAN=OUT/"assay"
PAIR=(SEL/"G.bin",SEL/"Unicell.bin")


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_lock():
    locked=json.loads(F.read_text())
    for name,val in locked['inputs'].items():
        assert sha(ROOT/name)==val,name
    if MARK.is_file():
        m=json.loads(MARK.read_text())
        assert m['seal']==sha(F)
        assert m['opened']>=locked['sealed']
    return locked


def latency(tmp):
    e=build("latency",tmp)
    result=subprocess.check_output([e,PAIR[0]],text=True)
    data=[]
    for line in result.splitlines():
        tag,n,b,p50,p95,p99,x=line.split()
        data.append(dict(setting=int(tag),cells=int(n),bundles=int(b),p50_us=float(p50),p95_us=float(p95),
                         p99_us=float(p99),checksum=int(x)))
    assert len(data)==4 and all(0<r['p95_us']<1500 for r in data)
    return data


def freeze(tmp):
    assert not F.exists() and not MARK.exists()
    runs,overlap=read_files()
    ancestry(runs)
    assert overlap>0
    dump(OUT/'ast.json',audit(),True)
    tests=[]
    for test,args in [('unit',[PAIR[0]]),('apparatus',[])]:
        for checked in [False,True]:
            executable=build(test,tmp,checked)
            line=subprocess.check_output([executable,*args],text=True)
            tests.append(dict(test=test,sanitized=checked,result=line))
            print(test,checked,line.strip(),flush=True)
    dump(OUT/'fixtures.json',tests,True)
    dump(OUT/'latency.json',latency(tmp),True)
    for tag in ["examine","socket_test"]:
        build(tag,tmp)
    worlds={f"H{i+1}" if i<3 else "pasture":[81000000+i*1000000+j for j in range(256)] for i in range(4)}
    worlds.update({f"socket_{i}":[85000000+i*10000+j for j in range(256)] for i in range(3)})
    dump(OUT/'worlds.json',worlds,True)
    files=[p for p in SRC.glob("*") if p.is_file()]
    files+=[p for p in SEL.rglob("*") if p.is_file()]
    files+=[OUT/x for x in ("upstream.before.json","EVAL_PLAN.md","MEASURES.md","worlds.json","fixtures.json","ast.json","latency.json")]
    frozen={str(p.relative_to(ROOT)):sha(p) for p in files}
    for p in files:p.chmod(0o444)
    dump(F,dict(inputs=frozen,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
                sealed=now(),platform="MuJoCo 4.0.0 CPU",
                executable={name:sha(Path(tmp)/name) for name in ("examine","socket_test")}),True)
    F.chmod(0o444)
    return verify_lock()


def execute(tmp,out,threads,proof=True):
    frozen=verify_lock()
    assert MARK.exists()
    tmp=Path(tmp);out=Path(out)
    for name in ['examine','socket_test']:
        if not (tmp/name).is_file():build(name,tmp)
        if proof:assert sha(tmp/name)==frozen['executable'][name]
    cmd=[[tmp/'examine',*PAIR,out/'panel.bin',str(threads)],[tmp/'socket_test',PAIR[0],out/'socket.csv']]
    runs=[]
    for c in cmd:
        t0=time.time()
        with subprocess.Popen(c,cwd=tmp,text=True,stdout=subprocess.PIPE) as p:
            stdout=p.communicate()[0]
            assert p.returncode==0
            runs.append(dict(binary=c[0].name,pid=p.pid,stdout=stdout,started=t0,finished=time.time()))
    return runs


def exact(a,b):
    n=0
    with a.open('rb') as aa,b.open('rb') as bb:
        while True:
            x=aa.read(1<<20); y=bb.read(1<<20)
            assert x==y,(str(a),str(b),n)
            n+=len(x)
            if len(x)==0:break
    return n


def run_one(label):
    assert label in ("primary","replay1","replay2")
    verify_lock()
    if label=="primary":
        dump(MARK,dict(seal=sha(F),opened=now(),pid=os.getpid()),True)
        MARK.chmod(0o444)
    else:
        assert (PAN/'primary.json').exists() and MARK.exists()
    marker=PAN/f"{label}.json"
    assert not marker.exists()
    with tempfile.TemporaryDirectory() as tmp:
        dest=PAN if label=="primary" else Path(tmp)
        runs=execute(tmp,dest,16)
        checks={}
        for name in ('panel.bin','socket.csv'):
            path=dest/name
            checks[name]=dict(bytes=exact(PAN/name,path),sha256=sha(path))
            assert checks[name]['bytes']>0
            if label=='primary':path.chmod(0o444)
        dump(marker,dict(label=label,runs=runs,records=checks,workers=16),True)
        marker.chmod(0o444)
        print(label,checks,flush=True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="freeze":
        with tempfile.TemporaryDirectory() as tmp:freeze(tmp)
    else:run_one(mode)

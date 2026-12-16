"""Existing A100 session only. Isolated working folder, bounded subprocess, immutable receipt."""
from pathlib import Path
import os,subprocess as sp,json,time,hashlib,base64,sys,tarfile,io,shutil
from pin import SRC,OUT,sha,dump
CB='/home/quyaonan/.local/bin/colab'
SESSION='bm-cell-a100'
LABEL='gpu-a100-hm-ass1c0-2vngyf1xeupt6'
FILES='kernel.hpp base.hpp poisson.inc match.hpp cpu.cpp tidal2d.hpp batch.cu body.hpp legacy.hpp probe.py evolve.py build.sh'.split()
def run(command,*args,timeout=240):
    return sp.check_output([CB,command,'-s',SESSION,*map(str,args)],stderr=sp.STDOUT,text=True,timeout=timeout)
def call(script,name):
    path=tmp/(name+'.py')
    path.write_text(script)
    try:return run('exec','--timeout','215','-f',path)
    except sp.CalledProcessError as error:print(error.output,flush=True);raise
def check_session():
    assert LABEL in sp.check_output([CB,'sessions'],text=True)
def prepare():
    check_session()
    log=OUT/'logs'
    data=io.BytesIO()
    with tarfile.open(fileobj=data,mode='w:gz') as tar:
        for f in FILES:tar.add(SRC/f,arcname=f)
    out=call(f"""
def prepare_eleven_a():
    import tarfile, pathlib, base64, io, hashlib, subprocess as sub
    d=pathlib.Path({dest!r})
    d.mkdir(exist_ok=False)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode({base64.b64encode(data.getvalue())!r})),mode="r:gz") as arc:
        arc.extractall(d,filter='data')
    for f,h in {source!r}.items():assert hashlib.sha256((d/f).read_bytes()).hexdigest()==h
    for command in (['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],['nvcc','--version'],['bash','build.sh','.']):
        if command[0]=='bash':command.append('80')
        p=sub.run(command,cwd=d,stdout=sub.PIPE,stderr=sub.STDOUT,text=True)
        print(p.stdout,flush=True)
        p.check_returncode()
    print("MICRO",sub.check_output(["python3","-B","probe.py",".","cloud"],cwd=d,text=True).strip())
    print('READY',d)
prepare_eleven_a()
""",'prep')
    print(out)
    assert 'READY' in out and out.count('0 bytes spill stores, 0 bytes spill loads')==3
    probe_row=json.loads(next(line[6:] for line in out.splitlines() if line.startswith('MICRO ')))
    dump(log/'a100.json',probe_row,True)
    (log/'sm80.log').write_text(out)
    dump(log/'remote.json',dict(directory=dest,sources=source),True)
def launch():
    from protocol import check
    check()
    assert (OUT/'PRIMARY_STARTED.json').exists()
    assert json.loads((OUT/'logs/remote.json').read_text())['sources']==source
    out=call(f"""
def seed_eleven_a():
    import subprocess as sp,os,pathlib,hashlib
    d=pathlib.Path({dest!r})
    for k,h in {source!r}.items():assert hashlib.sha256((d/k).read_bytes()).hexdigest()==h
    with (d/'evolution.log').open('x') as f:
        p=sp.Popen(['python3','-B','-u','evolve.py','6,7,8','cloud','.','evaluate'],cwd=d,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),start_new_session=True,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT)
    print('STARTED',p.pid)
seed_eleven_a()
""",'launch')
    print(out,flush=True)
    assert 'STARTED' in out
def fetch():
    import concurrent.futures
    until=time.monotonic()+2100
    while True:
        r=sp.run([CB,'ls','-s',SESSION,dest+'/cloud'],capture_output=True,text=True,timeout=60)
        if 'receipt.json' in r.stdout:break
        if time.monotonic()>until:raise TimeoutError('check remote progress')
        time.sleep(9)
    targets=['cloud/receipt.json','cloud/island_6.npz','cloud/island_7.npz','cloud/island_8.npz','evolution.log']
    r=call(f"""
def eleven_a_hash():
    import hashlib,json,pathlib
    d=pathlib.Path({dest!r})
    print('REMOTE_DIGEST '+json.dumps({{k:hashlib.sha256((d/k).read_bytes()).hexdigest() for k in {targets+FILES!r}}}))
eleven_a_hash()
""",'fetch')
    dig=json.loads(next(i.split(' ',1)[1] for i in r.splitlines() if i.startswith('REMOTE_DIGEST ')))
    assert all(dig[k]==v for k,v in source.items())
    def get(k):
        p=tmp/Path(k).name
        for i in range(5):
            p.unlink(missing_ok=True)
            try:run('download',dest+'/'+k,p)
            except (sp.CalledProcessError,sp.TimeoutExpired): continue
            if sha(p)==dig[k]:return
        raise RuntimeError(k)
    with concurrent.futures.ThreadPoolExecutor(3) as e:list(e.map(get,targets))
    cloud=OUT/'selection/cloud';cloud.mkdir()
    for k in targets:
        fn=Path(k).name
        shutil.copyfile(tmp/fn,cloud/fn)
    dump(OUT/'logs/transport.json',dig,True)
    print('CLOUD VERIFIED',dest,flush=True)
source={k:sha(SRC/k) for k in FILES}
dest='/content/phase11a_'+hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()[:14]
if __name__=='__main__':
    tmp=Path(sys.argv[2]);print(dest,flush=True)
    dict(prepare=prepare,launch=launch,fetch=fetch)[sys.argv[1]]()

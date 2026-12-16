"""Source-only engineering and biological gates. Never evaluates a held-out address."""
import sys,subprocess as sp,time,hashlib,tempfile,shutil
from concurrent.futures import ThreadPoolExecutor
from fixtures import *
from evolve import rand
from design import simulate,tape
from panels import tasks,evaluate
from train_pair import BUILD
from ast_gate import audit as source_audit
import mature

TRAIN='base.hpp kernel.hpp terminal.hpp contacts.hpp conduit.hpp world2d.hpp match.hpp cpu.cpp poisson.inc batch.cu probe.py evolve.py'.split()
def abi():
    return {k:sha(SRC/k) for k in TRAIN}

def build(folder,key):
    path=Path(folder)
    cmd=['g++','-std=c++17','-O3','-march=native','-fno-math-errno','-fopenmp']
    if key in ('pool','trial'):
        arg='pool_check.cpp' if key=='pool' else 'trial.cpp'
        cmd+=['-fPIC','-shared',arg]
        out=path/(key+'.so')
    elif key=='instrumented':
        cmd+=['-O1','-no-pie','-fno-omit-frame-pointer','-fsanitize=address,undefined','-fno-sanitize-recover=all','unit.cpp']
        out=path/key
    else:
        cmd+=[key+'.cpp'];out=path/key
    sp.run(cmd+['-o',out],cwd=SRC,check=True)
    return out
def binaries(tmp,keys):
    with ThreadPoolExecutor(max_workers=6) as w:
        return dict(zip(keys,w.map(lambda k:build(tmp,k),keys)))

def run_dev(folder,site,steps,tmp):
    folder.mkdir(exist_ok=False)
    meta=dict(site=site,steps=steps,source_start=time.time(),sources=abi(),device=sp.check_output(
        ['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],text=True).strip())
    dump(folder/'run.json',meta,True)
    for arch in [80,120]:
        cmd=[c.replace('sm_120','sm_'+str(arch)) for c in BUILD]
        with (folder/f'nvcc{arch}.log').open('xb') as out:sp.run(cmd+[tmp/f'g{arch}.so'],cwd=SRC,check=True,stdout=out,stderr=sp.STDOUT)
    lib=tmp/'g120.so'
    with (folder/'parity.json').open('xb') as out:sp.run([sys.executable,'-B','probe.py',lib,'128'],cwd=SRC,check=True,stdout=out)
    with (folder/'progress.log').open('xb') as out:sp.run([sys.executable,'-B','mature.py',lib,folder/'mature.npz',str(site),str(steps)],cwd=SRC,check=True,stdout=out)
    assert abi()==meta['sources']

def engineering(folder,tmp):
    p=binaries(tmp,('unit','instrumented','sanity'))
    dump(folder/'online.json',source_audit(),True)
    for key,name in [('unit','unit.json'),('instrumented','sanitized.json')]:
        with (folder/name).open('xb') as out:sp.run([p[key]],check=True,stdout=out)
    assert (folder/'unit.json').read_bytes()==(folder/'sanitized.json').read_bytes()
    for w in (3,4):
        a=folder/f'sanity{w}.i32'
        with a.open('xb') as out:sp.run([p['sanity'],str(1200800000+w*10000),'512','512',str(w)],check=True,stdout=out)
        print('W',w,'blind mean',sonar(a.read_bytes())['blind_R'],flush=True)
def preview(folder,tmp):
    assert abi()==get(folder/'run.json')['sources']
    p=binaries(tmp,('trial','switch','latency'))
    z=np.load(folder/'mature.npz',allow_pickle=False)
    order=np.argsort(-z['totals'][-1,:,0],kind='stable')[:8]
    cand=z['pop'][-1][order]
    a=np.stack([tasks(k,1219010000,128,[3,4]) for k in cand])
    r=evaluate(p['trial'],a,threads=16)['R'].reshape(8,128).copy()
    r.tofile(folder/'runoff.i64')
    g=cand[int(r.sum(1).argmax())]
    dna=folder/'candidate.bin';g.tofile(dna)
    print('dev',len(z['pop']),r.mean(1),flush=True)
    sp.run([p['switch'],dna,folder/'switch.csv'],check=True)
    with (folder/'latency.txt').open('xb') as out:sp.run([p['latency'],dna],check=True,stdout=out)
    layout=bins([g,g,g],DEV_BASE)
    v,sec=simulate(p['trial'],layout)
    print('preview',sec,'s',audit(v,layout),flush=True)
    with (folder/'preview.i64').open('xb') as out:out.write(tape(v))
    tests,gate,sw=grade(v,(folder/'switch.csv').read_bytes())
    dump(folder/'tests.json',tests,True)
    dump(folder/'graduation.json',gate,True)
    dump(folder/'socket.json',sw,True)
    print(gate,flush=True)
    return gate
def commit(location):
    assert not (OUT/'PRIMARY_STARTED.json').exists()
    data=outcomes(location)
    assert not DEV.exists()
    shutil.copytree(location,DEV)
    dump(OUT/'fixtures.json',data,True)
    verify()
if __name__=='__main__':
    act=sys.argv[1]
    folder=Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory(prefix='tide9a-dev-') as s:
        q=Path(s)
        if act=='run':run_dev(folder,int(sys.argv[3]),int(sys.argv[4]),q)
        elif act=='gate':engineering(folder,q)
        elif act=='preview':preview(folder,q)
        elif act=='commit':commit(folder)
        else:raise ValueError(act)

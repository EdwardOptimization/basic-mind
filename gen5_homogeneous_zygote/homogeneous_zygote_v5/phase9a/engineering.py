"""Read-only recomputation of evidence collected from both GPUs and independent hosts."""
import ctypes as ct, hashlib,json,re,sys,tempfile,subprocess,os
from pathlib import Path
import numpy as np
from pin import SRC,OUT,sha,dump
from preflight import build,binaries
from pedigree import ARMS,DNAS,SEL,read_json
from protocol import authorized
from train_pair import FILES
from concurrent.futures import ThreadPoolExecutor

def generate(tmp):
    return binaries(tmp,('trial','pool','unit','switch','latency'))

def parse_latency(s):
    rows=[]
    for l in s.strip().splitlines():
        a=list(map(int,l.split()))
        rows.append(dict(zip("stress samples N_max median_ns p95_ns p99_ns checksum".split(),a,strict=True)))
    assert len(rows)==2 and rows[1]['N_max']==256 and rows[1]['samples']>=6000 and all(r['p95_ns']<1500000 for r in rows)
    return rows

def reprobe(file):
    lib=ct.CDLL(str(file))
    n=4096
    p=np.random.Generator(np.random.PCG64(1191000)).integers(256,size=(n,96),dtype='uint8')
    i=np.arange(n//4)
    a=np.stack([1200400000+i,i%5,197*i,np.array([1,4,16,64,128,256])[i%6]],axis=1).astype('i4')
    size=lib.pool_size()
    r=np.zeros((n,12),'i4')
    pools=np.zeros((n,size),'u1')
    lib.regen.restype=None
    lib.regen(*[ct.c_void_p(x.ctypes.data) for x in (p,a,r,pools)],n)
    return dict(count=n,sha256=hashlib.sha256(r).hexdigest(),pool_bytes=pools.size,
                pool_sha256=hashlib.sha256(pools).hexdigest(),delta=0)
def device():
    result={}
    source=read_json(SEL/'INPUTS.json')
    for k,v in source.items():
        assert sha((SRC if k in FILES else OUT)/k)==v
    for arch,model,name in [('120','RTX 5080','local'),('80','A100','a100')]:
        log=(OUT/f'logs/{name}_compile.log').read_text()
        assert model in log and 'sm_'+arch in log
        op=re.findall(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',log)
        assert len(op)==1 and op[0][1:]==('0','0')
        result['sm_'+arch]=dict(stack=int(op[0][0]),spill_store=0,spill_load=0,
            registers=int(re.search(r'Used (\d+) registers',log)[1]),
            shared_bytes=int(re.search(r'(\d+) bytes smem',log)[1]),
            model=log.splitlines()[1],compiler=re.search(r'release (\S+), V(\S+)',log)[2])
    return result

def matches():
    started=read_json(OUT/'HOLDOUT_STARTED.json')
    t=started['utc'];pids=set();records=[]
    for key in ['primary','replay1','replay2']:
        x=read_json(OUT/f'{key}.json')
        assert x['tag']==key and x['threads']==16 and x['pid'] not in pids
        assert x['elapsed']>=x['engine_seconds']>0 and x['elapsed']<=25
        assert x['different_bytes']==0 and x['bytes']==(OUT/'worlds.i64').stat().st_size
        assert x['sha256']==sha(OUT/'worlds.i64') and t<x['utc']
        first=read_json(OUT/'primary.json')
        assert x['library']==first['library'] and x['witness']==first['witness']
        assert x['electrical_sha']==sha(OUT/'switch.csv') and x['electrical_bytes']==(OUT/'switch.csv').stat().st_size
        assert (x['report_items'],x['scheduled_births'],x['energy_delta'])==(20480,35360,0)
        pids.add(x['pid']);records.append(x);t=x['utc']
    return records

def measure(exe,name):
    return parse_latency(subprocess.check_output([exe,OUT/name],text=True))
def evidence(binaries):
    authorized()
    host=reprobe(binaries['pool'])
    for tag in ['local','cloud']:
        r=read_json(SEL/tag/'receipt.json')['probe']
        assert all(r[k]==v for k,v in host.items())
    return dict(probe=host,hardware=device(),measurements=matches())
def main():
    with tempfile.TemporaryDirectory(prefix='9a-host-') as d:
        tmp=Path(d)
        binaries=generate(tmp)
        e=evidence(binaries)
        e['activation']={arm:measure(binaries['latency'],file) for arm,file in zip(ARMS,DNAS)}
        e['compiler']=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]
        dump(OUT/'engineering.json',e,True)
        print('host and both accelerators agree',e['probe']['pool_sha256'])
        print('full-load p95 ns',[a[1]['p95_ns'] for a in e['activation'].values()])
if __name__=='__main__':main()

from pin import *
from remote import FILES
import time
def read(p):return json.loads(p.read_text())
def gate():
    g=OUT/'logs'
    assert sha(SRC/'legacy.hpp')==sha(SRC.parent/'phase10c/kernel.hpp')
    u=read(g/'unit.json')
    assert u['water']==0 and u['solutes']==[0]*6 and u['D4_transforms']==8 and u['feedback']
    assert u['closed_steps']==u['open_steps']==30720 and u['leaked_bytes']==0
    assert len(read(g/'ast.json'))==2 and not any(i['violations'] for i in read(g/'ast.json'))
    trans=[]
    for k in (0,1):trans.append([list(map(int,r.split(','))) for r in (g/f'transmit{k}.csv').read_text().splitlines()])
    for a,b in zip(*trans):
        assert a[2]*b[1]>b[2]*a[1] and a[3]*b[1]>b[3]*a[1] and a[5]*b[4]>b[5]*a[4]
    a=read(g/'local.json');b=read(g/'a100.json')
    probes=[a['cpu'],a['gpu'],b['gpu']]
    common=lambda q:{k:v for k,v in q.items() if k!='seconds'}
    assert all(common(z)==common(a['gpu']) and z['lives']==512 and z['seconds']<1 for z in probes)
    for arch in ['80','120']:
        assert (g/('sm'+arch+'.log')).read_text().count('0 bytes spill stores, 0 bytes spill loads')==3
    assert not read(g/'ast.json')[0]['violations'] and read(g/'latency.json')['p95_ns']<1500000
    assert read(g/'unit.json')['leaked_bytes']==0
    return dict(probe=common(a['gpu']),seconds=[z['seconds'] for z in probes],preflight=True,shards=[[1,2,3,4,5],[6,7,8]],D4=True)
def inputs():
    names=FILES+['pin.py','audit.hpp','protocol.py','parallel.sh','remote.py','ast_gate.py','latency.cpp','unit.cpp','units.sh','inference.py','transmission.cpp']
    files=['upstream.before.json','EVAL_PLAN.md','fixtures.json']
    files+=['logs/'+s for s in ('a100.json','local.json','ast.json','latency.json','unit.json','sm80.log','sm120.log','remote.json','transmit0.csv','transmit1.csv')]
    return dict(code={k:sha(SRC/k) for k in names},evidence={k:sha(OUT/k) for k in files})
def check():
    assert read(OUT/'PRIMARY_STARTED.json')['inputs']==inputs()
if __name__=='__main__':
    dump(OUT/'fixtures.json',gate(),True)
    dump(OUT/'PRIMARY_STARTED.json',dict(start=time.time(),inputs=inputs(),assay='selection only'),True)
    check()

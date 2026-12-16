from pin import *
from remote import FILES
import time
def read(p):return json.loads(p.read_text())
def gate():
    g=OUT/'logs'
    x=read(OUT/'history_audit.json')
    assert x['pass'] and len(x['contrasts'])==12 and all(u['pass'] and u['holm']<.05 for u in x['contrasts'])
    assert len(x['witnesses'])==4
    for l,r in zip(x['witnesses'][::2],x['witnesses'][1::2]):
        assert l['central']==r['central'] and l['current']==r['current'] and (l['L']-l['R'])*(r['L']-r['R'])<0
    assert x['physics']==read(g/'history.json')
    assert x['physics']['closed_delta']==x['physics']['open_residual']==[0,0]
    a=read(g/'local.json');b=read(g/'a100.json')
    probes=[a['cpu'],a['gpu'],b['gpu']]
    common=lambda q:{k:v for k,v in q.items() if k!='seconds'}
    assert all(common(z)==common(a['gpu']) and z['lives']==512 and z['seconds']<1 for z in probes)
    for arch in ['80','120']:
        assert (g/('sm'+arch+'.log')).read_text().count('0 bytes spill stores, 0 bytes spill loads')==3
    assert not read(g/'ast.json')[0]['violations'] and read(g/'latency.json')['p95_ns']<1500000
    assert read(g/'unit.json')['leaked_bytes']==0
    return dict(probe=common(a['gpu']),seconds=[z['seconds'] for z in probes],history=True,shards=[[1,2,3],[4]])
def inputs():
    names=FILES+['pin.py','history.cpp','audit.py','protocol.py','remote.py','ast_gate.py','latency.cpp','unit.cpp','units.sh','inference.py']
    files=['upstream.before.json','history.csv','history_audit.json','HISTORY_PLAN.md','EVAL_PLAN.md','fixtures.json']
    files+=['logs/'+s for s in ('a100.json','local.json','ast.json','latency.json','unit.json','history.json','sm80.log','sm120.log','remote.json')]
    return dict(code={k:sha(SRC/k) for k in names},evidence={k:sha(OUT/k) for k in files})
def check():
    assert read(OUT/'PRIMARY_STARTED.json')['inputs']==inputs()
if __name__=='__main__':
    dump(OUT/'fixtures.json',gate(),True)
    dump(OUT/'PRIMARY_STARTED.json',dict(start=time.time(),inputs=inputs(),assay='selection only'),True)
    check()

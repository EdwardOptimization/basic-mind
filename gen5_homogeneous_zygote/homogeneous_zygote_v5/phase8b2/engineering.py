"""Software and physical accounting. Certification is independent of scientific sign."""
from protocol import *
from ast_gate import audit as scan
from fixtures import check, compile_at, run as fixtures_run
from pedigree import equal, read_files
from stats import material,comparisons
import platform
def meter(work):
    exe=Path(work)/'lat'
    subprocess.run(['g++','-std=c++17','-O3','-march=native',str(SRC/'latency.cpp'),'-o',exe],check=True)
    affinity=os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0,{min(affinity)})
        values=subprocess.check_output([exe,SEL/'DNA_B.bin'],text=True)
    finally:os.sched_setaffinity(0,affinity)
    return [dict(zip(['stress','calls','peak','p50_ns','p95_ns','p99_ns','checksum'],map(int,s.split()))) for s in values.splitlines()]
def sanitize(work):
    out=Path(work)/'unit'
    subprocess.run(['g++','-O1','-std=c++17','-fsanitize=address,undefined','-fno-sanitize-recover=all',
                    '-fno-omit-frame-pointer','-no-pie',SRC/'unit.cpp','-o',out],check=True)
    return subprocess.check_output([out],text=True).strip()
def audit_replays():
    a,b,c=[json.loads((OUT/(k+'.json')).read_text()) for k in ('primary','replay1','replay2')]
    assert len(set(t['pid'] for t in (a,b,c)))==3
    frozen=json.loads((OUT/'FROZEN.json').read_text())
    primary=json.loads((OUT/'PRIMARY_STARTED.json').read_text())
    assert primary['frozen']==sha(OUT/'FROZEN.json')
    assert frozen['utc']<=primary['utc']<=a['utc']<b['utc']<c['utc']
    for k in a:
        if k not in ('program','seconds','utc','pid'):assert a[k]==b[k]==c[k]
    assert a['threads']==16 and a['different_bytes']==0
    assert sha(OUT/'ledger.bin')==a['tape'] and sha(OUT/'frames.bin')==a['frames']
    raw=np.fromfile(OUT/'ledger.bin',REPORT)
    record=audit(raw)
    for k,v in record.items():assert v==a[k]
    assert raw.shape==(29184,)
    return dict(**record,executions=[dict(pid=r['pid'],name=r['program'],seconds=r['seconds'],
       threads=r['threads'],utc=r['utc']) for r in (a,b,c)],different_bytes=0,ledger=a['tape'],frames=a['frames'])
def exactness():
    data=split(np.fromfile(OUT/'ledger.bin',REPORT))
    # Undo rounding in the registered sum of five floating-point terms. All
    # pass/fail decisions still use the frozen calculation; disclose both.
    r={}
    for p in ('low','medium','high'):
        x=data[p]
        net=(x['hard']-2*x['first_hard'])*55250-(x['acid']-2*x['first_acid'])*8500
        tr=(net*np.arange(-2,3)[:,None]).sum(0)
        approx=dict(comparisons(data))[p+'/capacity_net_change']
        r[p]=dict(wins=int((tr>0).sum()),losses=int((tr<0).sum()),ties=int((tr==0).sum()),
           difference=float(np.max(abs(approx-tr/(384*10)))),R_worlds_changed=int((x['R'].ptp(axis=0)>0).sum()) if hasattr(x['R'],'ptp')
           else int((np.ptp(x['R'],axis=0)>0).sum()),state_worlds_changed=int((x['final'][0]!=x['final'][4]).sum()))
    return r
def specific():
    data=split(np.fromfile(OUT/'ledger.bin',REPORT)); rows={}
    for view,v in data.items():
        if view not in ('solo','pvp'): continue
        rows[view]=dict()
        for j in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22]:
            q=v[j]; t=q['timeline']
            rows[view][ACTIONS[j]]=dict(
               exact_matches=int((v[0]['final']==q['final']).sum()),
               unchanged_economy=int(sum(np.all(np.stack([v[0][k]==q[k] for k in
               ['R','soft','hard','acid','rent','motor','hurt','energy','steps']]),0))),
               suffix_shell=float((q['hard']-t[:,4,5]).mean()),suffix_soft=float((q['soft']-t[:,4,4]).mean()),
               prefix_R=float(np.maximum(0,t[:,4,3]-56400).mean()),
               survivors=int(q['alive'].sum()),first_position_earned=int(q['R'][0]))
    return rows
def compute(save=False):
    from seal import verify_lock
    verify_lock()
    f=check()
    with tempfile.TemporaryDirectory() as work:
        result=fixtures_run(compile_at(work),f['base'],512)
        equal(result,np.load(OUT/f['raw']))
        clean=sanitize(work)
        metrics=meter(work)
    for row in metrics:assert row['p95_ns']<1500000
    files={'ast.json':scan(),'replay_audit.json':audit_replays(),'precision.json':exactness(),
           'decomposition.json':specific(),'units.json':dict(sanitizers=clean,fixture_bytes=result.nbytes)}
    if save:
        dump(OUT/'latency.json',metrics,True)
        for name,obj in files.items():dump(OUT/name,obj,True)
    prev=json.loads((OUT/'latency.json').read_text())
    for j,row in enumerate(metrics):
        for k in ['calls','peak','checksum']:assert prev[j][k]==row[k]
        assert prev[j]['p95_ns']<1500000
    for name,obj in files.items():assert json.loads((OUT/name).read_text())==obj,name
    print("Engineering OK",metrics)
if __name__=='__main__':compute('--write' in sys.argv)

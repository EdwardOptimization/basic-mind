"""Four gates. Timing excludes compilation and warmup, includes the measured simulations."""
import subprocess,sys,ctypes as ct,time,hashlib,concurrent.futures as cf
import numpy as np
from pin import *
from evolve import start,prepare,trial
from fixtures import analyze,FILES,mini,mini_proof
import mature,tempfile
def measure(lib,unit,scan,iteration):
    p=[np.stack([start(i)]*2) for i in range(8)]
    dna,groups,ranks=prepare(p,range(8),0)
    dna=dna.reshape(8,2,-1,80)[:,0].copy().reshape(-1,80)
    a=groups.reshape(8,2,-1,4)[:,0].copy().reshape(-1,4)
    trial(lib,'evaluate',dna[:256],a[:64])
    first=1000200000
    def physics():
        xs=[]
        for k in (2,3):
            buf=subprocess.check_output([scan,str(first+(k-2)*1000),'512','0',str(k)])
            xs.append(np.frombuffer(buf,'i4').reshape(-1,15))
        return np.stack(xs)
    tic=time.perf_counter()
    def small():
        t=time.perf_counter()
        return mini(lib),time.perf_counter()-t
    with cf.ThreadPoolExecutor(3) as ex:
        checks=ex.submit(physics)
        unitlog=ex.submit(subprocess.check_output,[unit],text=True)
        r=trial(lib,'evaluate',dna,a).reshape(8,64,192,12)
        q=np.stack([np.take_along_axis(x[:,:,0],y,axis=1).sum(0) for x,y in zip(r,ranks)])
        assert np.all(r[a[:,1].reshape(8,64,48)[:,:,0]==0][:,:,0]==0)
        dt=time.perf_counter()-tic
        micro=ex.submit(small)
        dev,microtime=micro.result()
        raw=checks.result();log=unitlog.result()
    elapsed=time.perf_counter()-tic
    units=json.loads(log)
    modes={str(j+2):analyze(x) for j,x in enumerate(raw)}
    posN=(q>0).sum(1)
    gen0=dict(positive=posN.tolist(),seconds=dt,sha256=hashlib.sha256(q.tobytes()).hexdigest(),
              profitable_lives=int(sum((r[:,:,:,0]>0).flat)),empty_shell_positives=int(((r[:,:,:,0]>0)&(r[:,:,:,3]==0)).sum()))
    with tempfile.TemporaryDirectory() as td:
        tables,tests,profile=mature.inspect(dev,td)
    elapsed=time.perf_counter()-tic
    print('time',elapsed,'micro',microtime,'gen0',posN,posN.sum(),'unit',units,flush=True)
    for k,m in modes.items():print(k,m['blind']['double_R'],[[round(z['R'],2) for z in m[a].values()] for a in ('solo','four')])
    print(profile,flush=True)
    passed=bool(all(all(x['gates'].values()) for x in modes.values()) and profile['pass'] and posN.sum()>=32 and sum(posN>0)>=5 and units["main"]>10000 and max(units[k] for k in ("single","isolate","fixed"))<500)
    if iteration<0:return
    if not passed:raise SystemExit('Development qualification failed. Holdout remains locked.')
    name='sanity_%d.npy'%iteration
    with (OUT/name).open('xb') as f: np.save(f,raw)
    v=dict(raw=name,digest=sha(OUT/name),files={k:sha(SRC/k) for k in FILES},first=first,utc=time.time(),modes=modes,
        gen0=gen0,unit=units,code={p:sha(SRC/p) for p in ('unit.cpp','gate.py','evolve.py','kernel.hpp','batch.cu','match.hpp','cpu.cpp','probe.py','mature.py','protocol.py','trial.cpp','stats.py','graduation.py')},
        gates_seconds=elapsed,micro_seconds=microtime,micro=profile,passed=passed)
    with (OUT/'development.npz').open('xb') as f:np.savez_compressed(f,**dev,**{'panel_'+k:x for k,x in tables.items()})
    dump(OUT/'development_tests.json',tests,True)
    v['development_tests']=sha(OUT/'development_tests.json')
    v['mini_sha']=sha(OUT/'development.npz')
    mini_proof(v)
    (OUT/'logs/unit_pre.log').write_text(log)
    dump(OUT/'physics.json',{k:v[k] for k in ('raw','digest','files','first','utc','modes')},True)
    (OUT/'logs/gen0.log').write_text(json.dumps(gen0,sort_keys=True)+'\n')
    dump(OUT/'fixtures.json',v,True)
if __name__=='__main__':
    assert not (OUT/'fixtures.json').exists()
    measure(ct.CDLL(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))

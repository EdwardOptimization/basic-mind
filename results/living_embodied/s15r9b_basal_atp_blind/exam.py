"""R9b only. No training, selection or access to other champions."""
import runtime
import ctypes as ct, subprocess, time, json, hashlib
import numpy as np
from pathlib import Path
import integrity as p
import design as d
from streams import streams

shape=(9,32,5)
phases=dict(main=(0,16500),six=(16500,17700),waypoint=(17700,20700),transition=(20700,21300))
def inputs():
    data=[streams(s,330,True) for s in d.seeds]
    goals=np.empty((32,2048,2))
    for k,s in enumerate(d.seeds):
        a=np.random.default_rng(70000+s).uniform(-np.pi,np.pi,2048)
        goals[k]=np.column_stack([np.cos(a),np.sin(a)])
    jobs=[]
    for name,flag in zip(d.groups,d.flags):
        a='ABC'.index(name[0])
        jobs.extend((a,f,a,k,flag) for k in range(32) for f in range(5))
    return [np.array(jobs,'i'),p.genes(),*[np.stack(t) for t in zip(*data)],goals]

def audit(scores,records,probe,timing,traces):
    assert all(np.isfinite(x).all() for x in (scores,records,probe,timing))
    assert (timing>=0).all() and not scores[...,2].any()
    assert traces.shape==(*shape,4,32) and traces.any(-1).all()
    checks=np.concatenate([scores[...,3:4],probe[...,46:49]],axis=-1)
    expected=np.outer([x.bit_count() for x in d.masks],[240,24,30,12])*200
    assert (checks==expected).all()
    assert (records[...,19]>=.70).all()
    def close(a,b):return np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    close(records[...,19],.7+records[...,21]+40*records[...,22]+12*records[...,24])
    close(records[...,24],records[...,7]+.05*records[...,52])
    close(scores[...,4],records[...,19].mean(-1))
    close(probe[...,42],(probe[...,95]+probe[...,96])/2)
    assert np.array_equal(probe[...,45],(probe[...,44]>0)&(probe[...,42]>=40))
    for a,b in [(0,3),(1,4),(7,8)]:
        assert np.array_equal(records[a,:,:,:60],records[b,:,:,:60])
        assert not records[b,:,:,60:,22].any()
        assert not np.diff(records[b,:,:,59:,23],axis=-1).any()
    assert not records[:5,...,49].any() and not records[:5,...,51].any()
    assert (records[5:,...,49]<=records[5:,...,20]).all()
    p99={name:np.quantile(timing[...,lo:hi],.99,axis=(1,3)).tolist()
         for name,(lo,hi) in phases.items()}
    peak=max(np.max(x) for x in p99.values())
    assert peak<.2
    return dict(groups=d.groups,arenas=d.arenas,threads=32,physics='MuJoCo 4.2.0 FP64 cone=1 Newton12',
                lives=1440,clones=4320,controller_ticks=int(timing.size),physics_steps=int(timing.size*4),
                torque_checks=int(checks.sum()),torque_per_phase=dict(zip(phases,checks.sum((0,1,2)).astype(int).tolist())),
                max_abs_severed_torque=0,p99_ms_group_arena=p99,worst_p99_ms=peak,
                timing_limit_ms=.2,blind_main_ticks=4*160*330*45,
                trajectory_sha256={k:hashlib.sha256(traces[...,i,:].tobytes()).hexdigest() for i,k in enumerate(phases)},
                min_second_ATP_total=records[...,19].min(),native_assertions=True)

def evaluate(replay=False):
    p.check('sources','frozen','champion','stage2')
    subprocess.run(['bash','build.sh','native','exam'],check=True)
    lib=ct.CDLL(str(p.root/'tmp/exam.so'))
    lib.evaluate.restype=None
    start=p.utc()
    t=time.perf_counter()
    args=inputs()
    assert args[0].shape==(1440,5)
    result={k:np.zeros((*shape,*dims),dtype='u1' if k=='traces' else 'd') for k,dims in
            dict(scores=(5,),records=(330,53),probe=(97,),timing=(21300,),traces=(4,32)).items()}
    args.extend(result.values())
    assert all(x.flags.c_contiguous for x in args)
    lib.evaluate(1,1440,*[ct.c_void_p(x.ctypes.data) for x in args])
    elapsed=time.perf_counter()-t
    info=audit(**result)
    print('replay' if replay else 'exam',elapsed,'seconds',info['torque_checks'],'checks, max p99 ms',info['worst_p99_ms'],flush=True)
    for key,x in result.items():
        path=Path(f'raw/{key}.npy')
        if replay:
            y=np.load(path,mmap_mode='r')
            assert y.shape==x.shape and y.dtype==x.dtype
            if key!='timing':
                assert np.array_equal(x.view('u1'),y.view('u1')),key
            else:
                result[key]=y
        else:
            with path.open('xb') as f:np.save(f,x)
    if replay:
        old=json.loads(Path('results/audit.json').read_text())
        assert audit(**result)==old['checks']
    else:
        p.dump('results/audit.json',dict(start=start,finish=p.utc(),wall_seconds=elapsed,checks=info))
    return result

if __name__=='__main__': evaluate()

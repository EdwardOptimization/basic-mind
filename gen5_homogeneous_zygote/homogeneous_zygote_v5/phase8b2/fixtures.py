"""Confirmatory panels run before training. Extra panels are stress diagnostics."""
from pin import SRC, OUT, dump, sha
import numpy as np, json, time, subprocess, sys, tempfile
NAMES="idle constant scalar_hill reflex learned force_only random_walk orbit low_thrust spiral".split()
METRICS="R alive particles shells corrosion impact burst shell_contact_ticks".split()
FILES=["base.hpp","world2d.hpp","sanity.cpp","fixtures.py"]
PANELS=[[0,1,3,4],[0,2,3,4],[6,7,5,4],[8,9,3,4]]+[[j] for j in range(10)]
def run(exe,base,count):
    b=subprocess.check_output([exe,str(base),str(count),str(len(PANELS))])
    return np.frombuffer(b,dtype=np.int32).reshape(len(PANELS),count,len(NAMES),8)
def compile_at(folder):
    exe=folder+"/probes"
    subprocess.run(["g++","-std=c++17","-O3","-fopenmp",str(SRC/"sanity.cpp"),"-o",exe],check=True)
    return exe
def summarize(x):
    return dict(zip(METRICS,x.mean(0).tolist()),max_R=int(x[:,0].max()),positive=int((x[:,0]>0).sum()),n=len(x))
def analyze(a):
    assert a.shape==(14,512,10,8)
    base=a[:2].mean(0)
    L,F=base[:,4,0],base[:,3,0]
    rng=np.random.default_rng(802024)
    dif=L-3*F
    lower=float(np.quantile(dif[rng.integers(len(L),size=(20000,len(L)))].mean(1),.05))
    d={"mean_R_ratio":float(L.mean()/F.mean()),"lower95_learning_minus_3x_reflex":lower,
       "main":{NAMES[k]:summarize(a[[i for i in [0,1] if k in PANELS[i]],:,k].reshape(-1,8)) for k in range(5)},
       "stress":{NAMES[k]:summarize(a[2+int(k>=8),:,k]) for k in [5,6,7,8,9]},
       "solo":{NAMES[k]:summarize(a[k+4,:,k]) for k in range(10)}}
    d["gates"]={"idle":not a[:,:,0,:2].any(),"blind":not a[:,:,1:3,0].any(),
       "differential":bool(lower>0 and F.mean()>0 and base[:,3,2].mean()>0 and
       base[:,4,3].mean()>base[:,3,3].mean() and (a[:2,:,3,0][a[:2,:,3,3]==0]>0).any())}
    return d
def check():
    d=json.loads((OUT/"fixtures.json").read_text())
    assert d["inputs"]=={f:sha(SRC/f) for f in FILES}
    path=OUT/d["raw"]
    assert sha(path)==d["bytes"] and all(d["gates"].values())
    assert analyze(np.load(path))=={k:v for k,v in d.items() if k in ("mean_R_ratio","lower95_learning_minus_3x_reflex","main","stress","solo","gates")}
    return d
if __name__=="__main__":
    case=int(sys.argv[1])
    base=200000+case*512
    assert case>=0 and base+512<=300000 and not (OUT/"fixtures.json").exists()
    with tempfile.TemporaryDirectory() as tmp:
        a=run(compile_at(tmp),base,512)
    raw=OUT/f"sanity_{case}.npy"
    with raw.open('xb') as f:np.save(f,a)
    d=analyze(a)
    d.update(base=base,inputs={f:sha(SRC/f) for f in FILES},utc=time.time(),raw=raw.name,bytes=sha(raw))
    print(json.dumps(d["main"]),d["gates"],d["mean_R_ratio"],d["lower95_learning_minus_3x_reflex"])
    passed=all(d["gates"].values())
    dump(OUT/("fixtures.json" if passed else f"rejected_{case}.json"),d,True)
    assert passed
    check()

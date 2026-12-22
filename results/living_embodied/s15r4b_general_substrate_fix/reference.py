"""Independent source cross-checks for the report. No historical data."""
import runtime
import ctypes as ct
import json, subprocess
import numpy as np
from pipeline import dump,digest,loadgenes,check


def compare(genes):
    subprocess.run(["bash","build.sh","reference","ref"],check=True)
    lib=ct.CDLL(str(runtime.ROOT/"tmp/ref.so"))
    lib.baseline_check.restype=ct.c_double
    def ptr(v):
        return ct.c_void_p(v.ctypes.data)
    pre=json.loads((runtime.ROOT/"raw/pre.json").read_text())
    white=(.005*np.random.default_rng(71238).standard_normal((30000,16))).astype("f")
    assert digest(white)==pre["white"]["sha"]
    values=np.zeros((*white.shape,2),"d")
    lib.sensor_compare(ptr(white),len(white),ptr(values))
    part=values[5000:-16]
    res={}
    for i,name in enumerate(["R4","R4b"]):
        v=np.ascontiguousarray(part[:,:,i])
        res[name]=dict(imu_energy=float(np.square(v[:,:8]).sum(1).mean()),
                       dq_rms=float(np.sqrt(np.square(v[:,8:]).mean())))
    for k,v in res["R4b"].items():
        assert v==pre["white"][k]
    rng=np.random.default_rng(71235)
    for n in [6,8,12]:
        data=rng.normal(size=(128,68)).astype("f").astype("d")
        data[:,:50]=(data[:,:50]*.2).astype("f")
        data[:,62:65]=(data[:,62:65]*.25).astype("f")
        data[:,65]=-abs(data[:,65])
        data[:,66:]=1
        data[-32:,67]=0
        data[-16:,66]=0
        assert digest(data)==pre["fixtures"][str(n)][0]
        err=max(lib.baseline_check(ptr(g),ptr(data),n,len(data)) for g in genes)
        assert err==0
        res["A_vs_R3C_"+str(n)]=err
    return res


def reference():
    return compare([*np.load("raw/gen0.npy")[0,:,:60].astype("f"),loadgenes()[0]])


if __name__=="__main__":
    check("frozen","champion")
    dump("results/reference.json",reference())

"""Independent double precision reconstruction of the feature gates."""
import runtime
import csv, json
from pathlib import Path
import numpy as np
from pipeline import digest


def reference(x, n):
    imu = 3*n+np.r_[1,2,4:10]
    inputs = x[:,np.r_[imu,n:2*n,3*n+np.array([7,8,6])]]
    mu=inputs[0].copy()
    var=np.zeros_like(mu)
    features=np.zeros_like(inputs)
    targets=np.zeros((len(x),3))
    errors=np.zeros(len(x))
    def log(z):
        return np.sign(z)*np.log1p(abs(z))
    for t,s in enumerate(inputs):
        d=s-mu
        var += (d**2-var)*.005
        mu += d*.0005
        scale=np.sqrt(var)+1.e-5
        features[t]=.20*log((s-mu)/scale)
        targets[t]=.45*log((x[t,62:65]-mu[-3:])/scale[-3:])
        errors[t]=np.sqrt(np.mean(log((x[t,62:65]-s[-3:])/scale[-3:])**2))
    return dict(imu=features[:,:8],dq=features[:,8:8+n],self=features[:,-3:],target=targets,E=errors)


def audit(phase):
    report=json.loads(Path("raw/"+phase+".json").read_text())
    rng=np.random.default_rng(71236)
    rows=[]
    for n in (6,8,12):
        x=np.zeros((30000,68))
        x[:,np.r_[3*n+np.r_[1,2,4:10],n:2*n,62:65]]=(.2*rng.normal(size=(30000,11+n))).astype("f")
        assert digest(x)==report["fixtures"]["scale"+str(n)]
        ref=reference(x,n)
        for f in (.1,10.):
            scaled=reference((x*f).astype('f').astype(float),n)
            for group,old in ref.items():
                key=f"{n}_{group}_{f}"
                diff=scaled[group]-old
                norm=np.linalg.norm
                metrics=dict(first_tick_scale=norm(diff[0]),scale=norm(diff)/norm(old),
                    after_first=norm(diff[1:])/norm(old[1:]))
                for arm in ('BD' if group in ('imu','dq') else 'CD'):
                    measured=report["arms"][arm]
                    for j,value in metrics.items():
                        np.testing.assert_allclose(value,measured[j][key],rtol=1e-10,atol=1e-14)
                    rows.append(dict(arm=arm,n=n,feature=group,factor=f,
                        first_abs_L2=measured['first_tick_scale'][key],
                        first_rel_L2=measured['first_tick_relative'][key],
                        full_rel_L2=measured['scale'][key],from_tick_2_rel_L2=measured['after_first'][key]))
                    assert metrics['after_first']<.02
    return rows


if __name__=="__main__":
    rows=audit("champion")
    with open("results/unit_scaling.csv","x") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

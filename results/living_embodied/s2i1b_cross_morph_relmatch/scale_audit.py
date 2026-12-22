"""Independent scalar reconstruction. No controller, PGPE or GPU imports."""
import runtime
import math, json
from pathlib import Path
import numpy as np

def feature(x, factor):
    ms=[0.0]*3
    rows=[]
    for t,v in enumerate(x):
        f=[]
        for i,s in enumerate(v):
            y=float(s)*factor
            if not t:ms[i]=y*y
            ms[i]+=.005*(y*y-ms[i])
            f.append(.45*math.copysign(math.log1p(abs(y)/(math.sqrt(ms[i])+1e-7)),y))
        rows.append(f)
    return np.array(rows)

def norm(a):
    return math.sqrt(math.fsum(u*u for u in a.ravel()))

def audit():
    clips=[]
    for name,size in [('train',12),('test',8)]:
        with np.load('raw/demos_'+name+'.npz') as lib:
            assert lib.files==['s_other']
            x=lib['s_other']
        assert x.shape==(size,500,3) and x.dtype==np.float32 and np.isfinite(x).all()
        clips.extend([p.tobytes() for p in x])
    assert len(set(clips))==20
    stream=np.load('raw/demos_train.npz')['s_other']
    raw=json.loads(Path('raw/pre.json').read_text())
    rows=[]
    for n in [6,8,12]:
        clip=stream[n%12,:256]
        ref=feature(clip,1.)
        for scale in [.1,10.]:
            out=feature(clip,scale)
            diff=out[1:]-ref[1:]
            val=norm(diff)/norm(ref[1:])
            matches=[r['after_first'] for a in ['C','D'] for r in raw['arms'][a]['scaling'] if r['group'] in ('target','teacher_f') and r['factor']==scale and r['n']==n]
            assert len(matches)==4
            err=max(abs(k-val) for k in matches)
            assert err<1e-14
            j=np.argmax((diff**2).sum(1))+1
            rows.append(dict(width=n,train_clip_index=n%12,factor=scale,error=val,passes=val<.02,max_cpp_difference=err,
                             numerator=norm(diff),denominator=norm(ref[1:]),peak_tick=int(j),
                             peak_s_other=clip[j].tolist(),peak_f=ref[j].tolist(),peak_scaled_f=out[j].tolist(),
                             error_energy_by_axis=((diff**2).sum(0)/(diff**2).sum()).tolist(),
                             error_energy_ticks_1_to_10=norm(diff[:10])**2/norm(diff)**2))
    return rows

if __name__=='__main__':
    r=audit()
    Path('results/scale_audit.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r[0],indent=2))

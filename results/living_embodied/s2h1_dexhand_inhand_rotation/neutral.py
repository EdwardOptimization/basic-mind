from physics import *
from streams import train_go
import json
def score(w,z):
    k=2*(w*z).sum(-1)/((w*w).sum(-1)+(z*z).sum(-1)+1e-8)
    return np.stack([k[:6000].reshape(12,500)[:,20:].mean(),k[6000:].reshape(20,150)[:,10:].mean()])
def static(n):
    m=model(n); d=mj.MjData(m)
    mj.mj_forward(m,d)
    assert d.ncon==0 and not d.qfrc_constraint[6:].any()
    u=[];w=[];cnt=[];load=[]
    fingers=np.flatnonzero(m.geom_contype==4)
    for t in range(36000):
        if t%4==0:
            R=np.empty(9);mj.mju_quat2Mat(R,d.qpos[3:7])
            w.append(R.reshape(3,3)@d.qvel[3:6])
        mj.mj_step(m,d)
        x,y,z=d.qpos[:3];u.append(x*x+y*y<.007225 and .015<z<.135)
        if t>=2000:
            ids={int((j-fingers[0])//4) for c in d.contact if c.dist<=0 for j in c.geom if j in fingers}
            cnt.append(len(ids))
            load.append(np.max(abs(d.qfrc_constraint[6:])))
    assert not d.warning.number.any()
    return dict(initial_contacts=0,U=float(np.mean(u)),min_contacts=min(cnt),last=cnt[-1],max_load=max(load),K=score(np.asarray(w),train_go()).tolist())
def shake(name):
    log=np.load('raw/'+name+'.npz')['log']
    z=train_go()
    return np.array([score(np.vstack([np.zeros(3),a[3:-1:4,3:6]]),z) for a in log]).tolist()
if __name__=='__main__':
    r={str(n):dict(rest=static(n),native=shake('native'+str(n)),warp=shake('fusedwarp'+str(n))) for n in [16,20]}
    print(r); Path('results/neutral.json').write_text(json.dumps(r,indent=2))

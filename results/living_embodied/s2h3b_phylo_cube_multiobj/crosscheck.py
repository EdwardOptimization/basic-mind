"""Independent NumPy check of all formal native readouts from 50 Hz series."""
import runtime,csv,json
import numpy as np
from pathlib import Path
def audit():
    out=[]
    with np.load('raw/input1.npz') as f:
        seeds=f['seeds'];goal=f['targets'][f['order'][:,-14:]]
    assert np.array_equal(seeds,np.arange(8501,8533))
    with np.load('raw/input0.npz') as f:assert np.array_equal(f['seeds'],np.arange(8601,8617))
    summed={(r['arm'],r['hand'],r['object'],r['capacity'],r['mode']):r for r in csv.DictReader(open('results/summary.csv')) if r['scope']=='All' and r['hand']!='0'}
    assert len(summed)==165
    for key,r in summed.items():
        a,n,o,cap,mode=key
        code=['Full','NoPlastic','WrongTarget','DoubleScale'].index(mode)
        with np.load(f'raw/blind_{a}_{n}_{o}_{cap}_{code}_-1.npz') as f:
            t=f['series'][:,-2800:].reshape(32,14,200,7)
        w=t[:,:,:,:3]
        speed=np.linalg.norm(w,axis=3)
        alignment=np.einsum('ijkl,ijl->ijk',w,goal)
        K=(t[...,3]*2*alignment/(1+speed**2+1e-8)).mean(2)
        cos=(t[...,3]*alignment/np.where(speed==0,1,speed)).mean(2)
        ok=(K>=.2)&(cos>=.5)
        labels=t[...,6]
        change=sum((labels==j).any(2).astype(int) for j in [-3,-2,-1,1,2,3])>=2
        change&=t[...,3].all(2)
        base=np.argsort(forder(goal),axis=1)[:,:6]
        passed=np.take_along_axis(ok,base,axis=1)
        ks=np.take_along_axis(K,base,axis=1)
        xyz=(ks[:,:3]+ks[:,3:])/2
        k3=np.exp(np.mean(np.log(.05+np.clip(xyz,0,None)),1))-.05
        for name,val in [('K',K.mean()),('K3',k3.mean()),('pass',ok.mean()),('three',(passed[:,:3]|passed[:,3:]).all(1).mean()),('six',passed.all(1).mean())]:
            assert abs(float(r[name])-val)<1e-12,(key,name,val)
        if o=='RoundedCube':
            assert abs(change.mean()-float(r['face_change']))<1e-14 and abs((change&ok).mean()-float(r['pass_flip']))<1e-14
        diff=np.ptp(w,axis=1)
        out.append(dict(arm=a,hand=n,object=o,capacity=cap,mode=mode,strict=int(ok.sum()),face=int(change.sum()) if o=='RoundedCube' else None,both=int((change&ok).sum()) if o=='RoundedCube' else None,identical_14=int((diff==0).all((1,2)).sum()),trials=448))
    assert len(out)==165
    return out
def forder(goal):
    return np.where(np.max(abs(goal),axis=2)==1,np.argmax(abs(goal),axis=2)+3*(goal.sum(axis=2)<0),6)
if __name__=='__main__':
    rows=audit()
    path=Path('results/readout_audit.json')
    if path.exists():assert json.loads(path.read_text())==rows
    else:path.write_text(json.dumps(rows,indent=2))
    print('PASS',len(rows)*448)
    for a in 'ABCDZ':
        for m in [0,4,8,16,32]:
            selected=[r for r in rows if r['arm']==a and r['capacity']==str(m) and r['mode']=='Full' and r['object']=='RoundedCube']
            print(a,m,*[sum(r[k] for r in selected) for k in ['strict','face','both','identical_14']])

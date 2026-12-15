"""Independent integer DP, family reconstruction and raw receipt audits."""
import math,csv,json
from records import DOM,load,ARMS
import numpy as np

def convolution(v):
    ways=[1]
    for j in v:
        k=abs(j)
        if k:
            pad=[0]*k
            ways=[x+y for x,y in zip(ways+pad,pad+ways)]
    return sum(ways[sum(j for j in v if j>0):])/sum(ways)
def verify(score):
    x,z,w=load()
    with open(score/'tests.csv') as src: tests=list(csv.DictReader(src))
    assert len(tests)==213
    done=0;dif=[]
    for j,key in enumerate(DOM):
        main=x[j,:,4]
        for test in tests:
            if test['domain']!=key:continue
            item=test['contrast']
            which=test['metric']
            def metric(y):
                return {'energy':y.energy[:,-1],'survive':y.live[:,-1],
                    'safe_rounds':y.solved.sum(1),'breaks_saved':-y.broken[:,-1]}[which]
            denominator=1
            if 'slope' in item:
                subset=range(5) if item[0]=='B' else range(5,9)
                coef=[-2,-1,0,1,2] if item[0]=='B' else [-9,-1,3,7]
                denominator=20 if item[0]=='B' else 70
                delta=sum(a*metric(x[j,:,b]) for a,b in zip(coef,subset))
            elif 'last8' in item:
                delta=main.solved[:,25:].sum(1)-main.solved[:,:8].sum(1)
            else:
                idx=ARMS.index(item)
                delta=metric(main)-metric(x[j,:,idx] if idx<16 else z[j,:,0])
            assert abs(float(test['mean'])-delta.sum()/(256*denominator))<1e-10
            assert sum(delta>0)==int(test['wins']) and sum(delta<0)==int(test['losses'])
            if which!='energy':
                d=delta.astype(int);d=d//max(1,math.gcd(*d.tolist()))
                p=convolution(d.tolist());assert float(test['p'])==p
                done+=1
            dif.append((test['p'],test['holm']))
        # Every living hash covers at least one physical integration. Absorbed rows are empty.
        for f,mask in [('sha',x[j].active),('neutral',x[j].neutral_fork)]:
            assert np.array_equal((x[j][f]!=np.void(bytes(32))),mask.astype(bool))
        assert np.array_equal(x[j,:,:15].state!=np.void(bytes(32)),x[j,:,:15].active.astype(bool))
        assert np.all(x[j,:,15].state==np.void(bytes(32)))
    p0=0
    for r in sorted(tests,key=lambda u:float(u['p'])):
        p0=min(1.,max(p0,(214-int(r['rank']))*float(r['p'])))
        assert p0==float(r['holm']) and (r['passed']=='True')==(p0<.05)
    assert done==159
    return dict(integer_dp=done,holm=len(dif),physical_receipts=int(x.active.sum()),
                shadow_receipts=int(x.neutral_fork.sum()),pool_receipts=int(x[:,:,:15].active.sum()))
if __name__=='__main__':
    from pin import OUT,dump
    target=OUT/'score'
    r=verify(target);dump(target/'crosscheck.json',r);print(r)

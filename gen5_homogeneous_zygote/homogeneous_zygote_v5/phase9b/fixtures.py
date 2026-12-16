"""Recompute the preflight from development-only evidence."""
from pin import dump,OUT,SRC,sha
from evolve import start,select
from dev_spectrum import score
from ast_gate import audit
import json,numpy as np,sys
D=OUT/'development'
def load(p):return json.loads(p.read_text())
def gate():
    a=audit()
    tests=[]
    for i in [0,1]:
        f=load(D/f'unit{i}.json')
        assert f==load(D/f'san{i}.json')
        assert f['isolate_steps']==1536 and f['leaked_bytes']==0 and f['untied']==i
        tests.append(f)
    latency=load(D/'latency.json')
    assert latency['cells']==1024 and latency['edges']==16384 and latency['p95_ns']<1500000
    for arch in [80,120]:
        s=(OUT/f'logs/sm{arch}.log').read_text()
        assert s.count('0 bytes spill stores, 0 bytes spill loads')==3 and f'sm_{arch}' in s
    scans={}
    for m in [3,4]:
        z=np.load(D/f'scan{m}.npz',allow_pickle=False)['a']
        assert z.shape==(108544,15)
        b=z[:81920];y=z[81920:].reshape(52,512,15)[:,:,0].mean(1)
        assert not np.any((b[:,0]>0)&(b[:,3]>=2)) and b[:,0].mean()<20
        scans[m]=dict(n=len(b),blind_R=float(b[:,0].mean()),double_R=0)
        for j,key in enumerate(['solo','pvp']):
            ref=y[6*j:6*j+6];cone=y[12+16*j:28+16*j]
            assert ref[0]==0 and ref[[1,2,4]].max()<100 and ref[5]<400 and cone.max()<850
            scans[m][key]=dict(R=dict(zip('idle mono shallow learn light single'.split(),ref.tolist())),scan=cone.tolist())
    p=np.load(D/'pilot.npz',allow_pickle=False)
    z=p['pop'];v=p['totals']
    assert z.shape==(128,128,80) and int(p['site'])==107 and np.array_equal(z[0],start(107))
    for g in range(127):assert np.array_equal(z[g+1],select(z[g],v[g,:,0],g,107))
    idx=np.argsort(-v[-1,:,0],kind='stable')[:8][p['runoff'][:,:,0].sum(0).argmax()]
    assert int(p['best'])==idx and z[-1,idx].tobytes()==(D/'pilot.bin').read_bytes()
    pilot=dict(parent=int(idx),site=107,first_mean=float(v[0,:,0].mean()/16),last_mean=float(v[-1,:,0].mean()/16))
    r=score(np.load(D/'spectrum.npz',allow_pickle=False)['raw'])
    assert r==load(D/'spectrum.json') and r['passed']==16 and r['n']==3072
    return json.loads(json.dumps(dict(ast=a,unit=tests,pilot=pilot,scans=scans,spectrum=r['passed'],latency=latency)))
if __name__=='__main__':
    obj=gate();dump(OUT/'fixtures.json',obj,True)
    print('development PASS',obj['pilot'],obj['spectrum'])

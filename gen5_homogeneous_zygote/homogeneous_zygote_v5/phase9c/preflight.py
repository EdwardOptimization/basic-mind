"""Reproduce all prerequisite decisions without using selection or external seeds."""
from pin import dump,OUT,SRC,sha
from ast_gate import audit
import json,numpy as np,sys,subprocess
from pathlib import Path
D=OUT/'development'
def load(p):return json.loads(p.read_text())
def take(exe,cols,*args):
    return np.frombuffer(subprocess.check_output([exe,*map(str,args)]),'i4').reshape(-1,cols)
def reproduce(root,save=False):
    p=Path(root)
    assert not save or not (OUT/'PRIMARY_STARTED.json').exists()
    def archive(name,**values):
        f=D/name
        if save:
            with f.open('xb') as stream:np.savez_compressed(stream,**values)
        with np.load(f,allow_pickle=False) as stored:
            assert set(stored.files)==set(values)
            for k,a in values.items():assert stored[k].tobytes()==a.tobytes()
    for source,name in [('candidate','feas'),('sanity','scan')]:
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-fopenmp',source+'.cpp','-o',p/name],cwd=SRC,check=True)
    z={f'cut{i}':take(p/'feas',25,2014700000,1024,16,i,-1,0) for i in (0,1,2,4,7,8)}
    for cap in (16,64,256,1024):z['cap'+str(cap)]=take(p/'feas',25,2014710000,32,cap,0,-1,520)
    z['barren']=take(p/'feas',25,2014720000,256,1024,0,0,0)
    archive('organism.npz',**z)
    for w in (3,4):archive(f'scan{w}.npz',a=take(p/'scan',15,2011000000+w*100000,512,512,w))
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
        b=z[:81920];y=z[81920:].reshape(52,512,15)[:,:,0]
        assert not np.any((b[:,0]>0)&(b[:,3]>=2)) and b[:,0].mean()<20
        s=dict(n=len(b),blind_R=float(b[:,0].mean()),double_R=0)
        for j,key in enumerate(['solo','pvp']):
            ref=y[6*j:6*j+6].mean(1);cone=y[12+16*j:28+16*j].mean(1)
            push=y[44+4*j].mean();profit=float((y[3+6*j]>0).mean())
            assert ref[0]==0 and max(push,*ref[[1,4,5]])<.03*ref[3]
            assert profit>=.75 and ref[3]>=25000
            s[key]=dict(R=dict(zip('idle mono shallow learn light single full_push'.split(),[*ref,push])),sensitivity_scan=cone.tolist(),coverage=profit)
        scans[m]=s
    cuts={}
    f=np.load(D/'organism.npz',allow_pickle=False)
    for i,k in zip((0,1,2,4,7,8),'Intact Single Isolate Fixed NoAssoc NoValue'.split()):
        x=f['cut'+str(i)]
        assert x.shape==(1024,25) and np.all(x[:,3]==i)
        assert np.array_equal(x[:,0],2014700000+np.arange(len(x)))
        rot=x[:,21]&65535
        assert np.all((rot>=16384)&(rot<=49152))
        assert set(x[:,22])==set(x[:,23])=={1,2,3}
        assert np.all((x[:,21]>>16)==(x[:,0]&1))
        if i==1:assert x[:,13].max()==1
        perf=lambda z:dict(n=len(z),R=float(z[:,4].mean()),positive=int((z[:,4]>0).sum()),fraction=float((z[:,4]>0).mean()),hard=float(z[:,6].mean()),acid=float(z[:,7].mean()))
        cuts[k]=dict(**perf(x),reflected=perf(x[1::2]),rotated=perf(x[::2]),W3=perf(x[x[:,1]==3]),W4=perf(x[x[:,1]==4]))
    for z in [cuts['Intact'],cuts['Intact']['reflected'],cuts['Intact']['rotated']]:
        assert z['R']>=8000 and z['fraction']>=.5
    assert max(cuts[k]['R'] for k in ('Single','Isolate','Fixed'))<.2*cuts['Intact']['R']
    growth={}
    for cap,low in [(16,0),(64,32),(256,96),(1024,256)]:
        z=f['cap'+str(cap)];m=float(z[:,12].mean()/768)
        assert len(z)==32 and low<m<=cap and z[:,13].max()<=cap
        growth[cap]=m
    b=f['barren']; assert len(b)==256
    barren=dict(N=float(b[:,12].mean()/768),survival=float(b[:,5].mean()))
    assert barren['N']<6 and barren['survival']>=.9
    return json.loads(json.dumps(dict(ast=a,unit=tests,scans=scans,feasibility=cuts,rich=growth,barren=barren,latency=latency,passed=True,
        archives={p.name:sha(p) for p in D.glob('*.npz') if p.name in ('scan3.npz','scan4.npz','organism.npz')})))
if __name__=='__main__':
    if len(sys.argv)>1:reproduce(sys.argv[1])
    obj=gate();dump(OUT/'fixtures.json',obj,True)
    print('development PASS',obj['feasibility']['Intact'],obj['rich'],obj['barren'])

from engine import *
import json,re
def inputs(name):
 m=mj.MjModel.from_xml_path('raw/'+name+'.xml')
 d=mj.MjData(m)
 full=schedule(881)
 a=np.concatenate([full[:250],full[1800:1860],full[2520:2550],full[2970:3130]])
 y=np.zeros((500,21),'f')
 for i,row in enumerate(a):
    if row[27]:mj.mj_resetData(m,d)
    r=np.empty(9);mj.mju_quat2Mat(r,d.qpos[3:7])
    y[i,:9+m.nu]=np.r_[d.qvel[:2],d.qvel[5],r[8],r[6:8],d.qvel[3:]]
    d.ctrl[:]=.16*row[10:10+m.nu] if i<250 else .09*np.random.default_rng(i).normal(size=m.nu)
    for _ in range(4):mj.mj_step(m,d)
 return birth(881),a,y,m.nu
def check(name,dna,arms):
 f,a,y,k=inputs(name)
 fpath=Path('raw/'+name+'_fixture.npz')
 if not fpath.exists():np.savez_compressed(fpath,f=f,a=a,y=y)
 with np.load(fpath) as z:
    for key,u in zip('fay',[f,a,y]):assert np.array_equal(u,z[key])
 cpu=np.stack([fixture(d,f,a,y,k,int(arm))[0] for d,arm in zip(dna,arms)])
 cuda=parity(dna,arms,f,a,y,k)
 diff=np.max(abs(cpu-cuda),axis=(1,2))
 print(name,'max parity',diff.max(),'amp',abs(cpu).max())
 return diff.tolist()
def invariance(name,dna):
 f,a,y,k=inputs(name)
 r=np.random.default_rng(192)
 base,h=fixture(dna,f,a,y,k,2,digest=True)
 for v in [-1000,1000]:
    b,g=fixture(dna,f,a,y,k,2,ext=v,digest=True)
    assert g==h and np.array_equal(b,base)
 mx=0
 for _ in range(48):
    p=r.permutation(k);x=y.copy();s=a.copy()
    x[:,9:9+k]=y[:,9+p];s[:,10:10+k]=a[:,10+p]
    x[:,4:6]=y[:,4+r.permutation(2)];x[:,6:9]=y[:,6+r.permutation(3)]
    b,_=fixture(dna,f,s,x,k,2)
    mx=max(mx,float(abs(b-base[:,p]).max()))
 scaled,_=fixture(dna,f,a,y,k,2,units=2)
 e=float(np.linalg.norm((scaled-base)[1:])/np.linalg.norm(base[1:]))
 assert mx<1e-14 and e<.01 and abs(base).max()>.02
 return dict(perm48=mx,v=0,state=h.hex(),unit_tick1=float(abs(scaled[0]-base[0]).max()),unit_after=e)
def audit():
 sources='\n'.join(Path(f).read_text() for f in ['brain.hpp','body.hpp','gpu.cu','native.cpp','reference.hpp'])
 code=re.sub('//.*','',sources)
 assert not re.search(r'(?i)\b(?:rbf|softmax|top_?k|nlms|center|cooldown|f_slow)\b|if\s*\(\s*(?:think|ood)',code)
 assert 'g.eval_synapse(' in code and 'g.eval_gate(' in code and 'p>R(.5)?0:motor*' in code
 return 'PASS'
def witness(a):
 m=a.reshape(POP,WORLDS,24).mean(1)
 ids=np.where((m[:,20]>.05)&(m[:,9]>.30)&(m[:,12]>m[:,11]))[0]
 assert len(ids)
 i=int(ids[np.argmax(m[ids,4])])
 return dict(count=len(ids),index=i,walk=m[i,20],babble=m[i,22],R2=m[i,9],fam=m[i,11],ood=m[i,12],U=m[i,4])
def gate():
 from train import init,ask
 dna=np.zeros((3,154),'f');dna[:,20:60]=phi
 pop=ask(init('A101'))[0]
 results={'static':audit(),'pop':POP,'worlds':WORLDS}
 assert fitness(np.array([0,0,0,0,1]))==0
 assert fitness(np.array([.01,1,0,1,1]))>0
 assert fitness(np.array([.01,0,0,0,1]))==.01
 for name in bodies:
    res=results[name]=invariance(name,dna[2])
    res['parity']=check(name,dna,[0,1,2])
    res['stress']=[]
    for sample in (pop,pop+np.random.default_rng(2).normal(0,.28,pop.shape).astype('f')):
        for arm in (0,1,2):res['stress'].append(max(check(name,sample,[arm]*POP)))
    assert max(res['parity']+res['stress'])<1.e-5
    z=trial(name,dna,[[0,0,64,2,3]],[991])[0][0]
    b=Batch(name,4,4);b.zero=True;b.capture()
    a=b.evaluate(np.zeros((4,154),'f'),np.zeros(4,'i'),range(10,14))
    assert z[4]==1 and abs(z[0])<.01 and (a[:,4]==1).all() and abs(a[:,0]).max()<.01
    res['zero']=[z[4],float(a[:,4].min()),z[0],float(abs(a[:,0]).max())]
    w=POP*WORLDS
    b=Batch(name,w,WORLDS)
    res['seconds']=[]
    for i in range(3):
        sample=pop if i==0 else pop+np.random.default_rng(501+i).normal(0,.28,pop.shape).astype('f')
        t=time.perf_counter()
        a=b.evaluate(np.repeat(sample,WORLDS,0),np.full(w,i,'i'),range(711,711+WORLDS))
        res['seconds'].append(time.perf_counter()-t)
        if i==0:res['gpu']=witness(a);np.save('results/'+name+'_screen.npy',a)
        print(name,i,res['seconds'][-1],a.mean(0))
    res['overflow']=0
    a,h=trial(name,pop,[[i,j,64,0,1] for i in range(POP) for j in range(WORLDS)],range(711,711+WORLDS))
    res['native']=witness(a)
    print(name,res)
 results['estimate_min']=sum(np.mean(results[n]['seconds']) for n in bodies)*9
 results['upper_min']=sum(max(results[n]['seconds']) for n in bodies)*9*1.12
 print(results)
 Path('results/gate.json').write_text(json.dumps(results,indent=2))
 assert 50<=results['estimate_min']<=75 and results['upper_min']<90
if __name__=='__main__':gate()

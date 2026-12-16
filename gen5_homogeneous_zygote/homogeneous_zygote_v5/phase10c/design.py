"""Independent holdout plans. Nominal capacity is never used as a predictor by the animal."""
import ctypes as ct, numpy as np, time
from evolve import rand
from pin import SRC
CAPS=[1,4,8,16,64,256,1024]
MAIN=['Tidal','Mixed']
CONTROLS=['Random','Fixed','Isolate','Silent']
FAMILIES=['Tidal','Reef','Mixed']
def schema():
    s=(SRC/'trial.cpp').read_text().split('enum Field{')[1].split('};')[0]
    f=[]
    for key in map(str.strip,s.split(',')):
        if key=='columns':break
        if '=' in key:
            name,n=key.split('=')[1].split('+')
            f.extend(name+str(i) for i in range(1,int(n)+1))
        else:f.append(key)
    return np.dtype([(name,'<i8') for name in f])
DT=schema()
TASK=np.dtype([(k,'<i4') for k in 'seed mode players focus cut cap medium spare'.split()]+[('dna','u1',(4,80))])
def array(dna,base,n,mode,caps,cut=0,medium=1,players=1,rivals=None):
    a=np.zeros((len(caps),n),TASK)
    a['seed']=np.arange(n)+base;a['mode']=np.resize(mode,n)
    a['players']=players;a['focus']=(np.arange(n)+np.arange(n)//2)%players
    a['cut']=cut;a['cap']=np.array(caps)[:,None];a['medium']=medium
    a['dna'][:,:,0]=dna
    if players==4:
        for j in range(4):
            a['dna'][:,np.arange(n),(a['focus'][0]+j)%4]=dna if not j else rivals[j-1]
    return a
def layout(dna,base,n=128,c=128):
    assert TASK.itemsize==352
    matrices={}
    for m in range(5):
        addr=base+m*1000
        for i in [0,2]:matrices[f'{FAMILIES[i]}.T{m}']=array(dna[i],addr,n,[m],CAPS)
        if m<3:continue
        random=((rand(addr+55000,(n,80))>>25).astype('i2')-64).astype('i1').view('u1')
        matrices[f'Random.T{m}']=array(random,addr,n,[m],CAPS[-3:])
        for i in [0,2]:
            for name,cut in zip(CONTROLS[1:],[4,2,9]):
                matrices[f'{FAMILIES[i]}.{name}.T{m}']=array(dna[i],addr,n,[m],CAPS[-3:],cut)
        for name,i,cap in [('Unicell',3,1),('InScale',4,256)]:
            matrices[f'{name}.T{m}']=array(dna[i],addr,n,[m],[cap])
    for medium in [0,1]:
        for size in [1,4]:
            for j,k in enumerate(FAMILIES):
                matrices[f'cross.{medium}.{size}.{k}']=array(dna[j],base+10000+size*10000,c,[3,4],[16],0,medium,size,dna[:3])
    return matrices,dna[:3]
def simulate(tmp,plans,threads=16):
    t=time.perf_counter()
    matrices,w=plans
    lib=ct.CDLL(str(tmp/'trial.so'))
    assert lib.size_report()==DT.itemsize
    a=np.concatenate([q.ravel() for q in matrices.values()])
    order=np.argsort(rand(516719,len(a)),kind='stable')
    v=np.ascontiguousarray(a[order])
    data=np.zeros(len(a),DT)
    assert lib.evaluate_trials(ct.c_void_p(v.ctypes.data),ct.c_void_p(data.ctypes.data),len(a),threads)==threads
    b=data[np.argsort(order)];off=0;y={}
    for name,p in matrices.items():
        y[name]=b[off:off+p.size].reshape(p.shape);off+=p.size
    assert off==len(b)
    for dna,name in zip(w,FAMILIES):
        z=np.zeros((4,1024,14),'i4')
        assert lib.witness(ct.c_void_p(dna.ctypes.data),1024,ct.c_void_p(z.ctypes.data))==0
        y['water.'+name]=z
    for m in range(5):
        a=matrices[f'Tidal.T{m}'][0]
        b=np.zeros((a.size,2),'i4')
        lib.drifting(int(a[0]['seed']),a.size,m,ct.c_void_p(b.ctypes.data))
        y[f'Drift.T{m}']=b
    return y,time.perf_counter()-t
def packed(y):return b''.join(x.tobytes() for x in y.values())
def unpack(plans,b):
    matrices,w=plans;off=0;y={}
    for k,p in matrices.items():
        y[k]=np.frombuffer(b,DT,p.size,off).reshape(p.shape);off+=y[k].nbytes
    for name in FAMILIES:
        k='water.'+name;y[k]=np.frombuffer(b,'i4',4*1024*14,off).reshape(4,1024,14);off+=y[k].nbytes
    for m in range(5):
        n=matrices[f'Tidal.T{m}'].shape[1]
        y[f'Drift.T{m}']=np.frombuffer(b,'i4',2*n,off).reshape(n,2);off+=n*8
    assert len(b)==off
    return y
def verify(plans,y):
    a,w=plans;inactive=0;tidal=0
    for k,p in a.items():
        b=y[k]
        for f in ('mode','seed'):assert np.array_equal(b[f],p[f])
        assert np.all(b['R']==np.maximum(b['energy']-41000,0))
        assert np.all((b['peak']<=p['cap'])&(b['peak']>0)) and b['peak_force'].max()<=416
        assert np.all((b['units']<=4)&(b['receptors']<=8))
        assert np.array_equal(b['terminal_n'],1+b['births']-b['deaths'])
        assert np.all(b['changed_edges']<=b['trained_edges']+b['quiet_edges'])
        assert np.all(b['score']==b['correct']-b['wrong'])
        assert np.all((b['steps']>0)&(b['steps']<=768))
        assert np.all(b['cell_ticks']<=p['cap']*768)
        for f,t in [('epN','cell_ticks'),('epU','uptake'),('epRight','correct'),('epWrong','wrong'),('epE','energy')]:
            tot=sum(b[f+str(i) if i else f] for i in range(8))
            assert np.array_equal(tot+(41000 if f=='epE' else 0),b[t])
        if p['medium'].max():
            assert not b['check_v'].any() and not b['check_m'].any()
            assert np.array_equal(b['world_debit'],b['world_intake'])
            ok=b['alive']>0
            assert np.all((b['energy']+b['hurt']+b['motor']+b['rent']+51*b['steps']-b['uptake'])[ok]==41000)
            tidal+=b.size
        if 'Silent.' in k or 'Isolate.' in k:assert not b['active_path'].any()
        for i in range(1,len(p)):
            mask=b[i-1]['peak']<p[i-1]['cap']
            assert b[i-1,mask].tobytes()==b[i,mask].tobytes(),k
            inactive+=int(mask.sum())
    for name in FAMILIES:
        v=y['water.'+name]
        assert v.shape==(4,1024,14) and np.array_equal(v[:,0,4],[0,4,7,2])
    return dict(rows=sum(v.size for v in a.values()),scheduled_births=sum(int(v['players'].sum()) for v in a.values()),
                focal_live_ticks=sum(int(y[k]['steps'].sum()) for k in a),inactive_pairs=inactive,conservative=tidal,
                water_trajectories=3*4*1024)

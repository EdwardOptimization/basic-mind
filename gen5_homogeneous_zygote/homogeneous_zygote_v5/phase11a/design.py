"""Blind pairing by environment, salt, capacity, independent lineage and intervention."""
from pathlib import Path
import ctypes as ct, numpy as np, time
from evolve import rand, ARMS
from pin import SRC
CAPS=[1,4,8,16,64,256,1024]
LOADS=['L0','L1','L2','L3','L4','L4X']
CUTS={'Fixed':4,'Freeze96':10,'Silent':9,'Isolate':2,'Random':0}
WATER=(*ARMS,*(f'Island{i}' for i in range(1,9)))
def schema():
    s=(SRC/'trial.cpp').read_text().split('enum Field{')[1].split('};')[0].strip()
    f=[]
    for key in map(str.strip,s.split(',')):
        if key=='columns':break
        if '=' in key:
            name,n=key.split('=')[1].split('+')
            assert f.pop()==name
            f.extend(name+str(i) for i in range(1,int(n)+1))
            if key.startswith('columns='):break
            f.append(key.split('=')[0])
        else:f.append(key)
    return np.dtype([(name,'<i8') for name in f])
DT=schema()
TASK=np.dtype([(k,'<i4') for k in 'seed mode cap cut env old'.split()]+[('dna','u1',(80,))])
def array(g,base,n,m,caps,cut=0,env=1,old=0):
    a=np.zeros((len(caps),n),TASK)
    a['seed']=np.arange(n)+base;a['mode']=np.resize(m,n)
    a['cut']=cut;a['cap']=np.array(caps)[:,None];a['env']=env;a['old']=old
    a['dna']=g
    return a

def layout(dna,base,n=128,c=32,water=1024):
    assert TASK.itemsize==104
    d={}
    for l,name in enumerate(LOADS):
        addr=base # Same exogenous draws across loads for differences-in-differences.
        env=2 if l==5 else 1
        d[name]=array(dna[0],addr,n,[min(4,l)],CAPS,env=env)
        for site in range(1,9):
            d[f'Island{site}.{name}']=array(dna[5+site],base+10000,c,[min(4,l)],CAPS,env=env)
    for l in [3,4]:
        for name,cut in CUTS.items():
            g=((rand(base+20000,(n,80))>>25).astype('i2')-64).astype('i1').view('u1') if name=='Random' else dna[0]
            d[f'{name}.L{l}']=array(g,base,n,[l],CAPS[-3:],cut)
        for arm,j,cap in [('InScale',5,256),('Unicell',4,1),('PriorKernel',1,16)]:
            d[f'{arm}.L{l}']=array(dna[j],base,n,[l],[cap],old=int(j==1))
        d[f'Rewired.L{l}']=array(dna[0],base,n,[l],[16,256],env=3)
    # Factorial: each of four DNA sources x two test media x two kernels.
    # L4 on primary DNA + C11 is already present in the main sweep.
    for j,base_arm in enumerate(ARMS[:4]):
        for world in (0,1):
            for old in (0,1):
                if j==0 and world and not old:continue
                d[f'X.{base_arm}.{world}.{old}']=array(dna[j],base,n,[4] if world else [3,4],[1024],env=world,old=old)
    for j,arm in enumerate(WATER[1:],1):
        d[f'Rewired.{arm}']=array(dna[j],base,n,[3,4],[16],env=3,old=int(j in (1,3)))
    return d,[(name,dna[i],int(i in (1,3)),water) for i,name in enumerate(WATER)]

def libraries(tmp):
    result=[]
    for j in (0,1):
        lib=ct.CDLL(str(tmp/f'trial{j}.so'))
        assert lib.size_report()==DT.itemsize
        result.append(lib)
    return result
def run(lib,a,threads):
    x=np.ascontiguousarray(a);out=np.zeros(len(x),DT)
    assert lib.evaluate_trials(ct.c_void_p(x.ctypes.data),ct.c_void_p(out.ctypes.data),len(x),threads)==threads
    return out
def simulate(tmp,plans,threads=16):
    t=time.perf_counter()
    matrices,w=plans
    libs=libraries(tmp);a=np.concatenate([q.ravel() for q in matrices.values()])
    order=np.argsort(rand(611719,len(a)),kind='stable')
    data=np.zeros(len(a),DT)
    for legacy in (0,1):
        ix=order[a['old'][order]==legacy]
        if len(ix):data[ix]=run(libs[legacy],a[ix],threads)
    off=0;y={}
    for name,p in matrices.items():
        y[name]=data[off:off+p.size].reshape(p.shape);off+=p.size
    for name,dna,j,n in w:
        z=np.zeros((4,n,14),'i4')
        assert libs[j].witness(ct.c_void_p(dna.ctypes.data),n,ct.c_void_p(z.ctypes.data))==0
        y['water.'+name]=z
    return y,time.perf_counter()-t
def packed(y):return b''.join(x.tobytes() for x in y.values())
def unpack(plans,b):
    matrices,w=plans;off=0;y={}
    for k,p in matrices.items():
        y[k]=np.frombuffer(b,DT,p.size,off).reshape(p.shape);off+=y[k].nbytes
    for name,_,_,n in w:
        k='water.'+name;y[k]=np.frombuffer(b,'i4',4*n*14,off).reshape(4,n,14);off+=y[k].nbytes
    assert len(b)==off
    return y
def verify(plans,y):
    matrices,w=plans
    assert list(y)==list(matrices)+['water.'+i[0] for i in w]
    for k,p in matrices.items():
        r=y[k]
        assert p.shape==r.shape
        for a,b in zip(['seed','mode','cap','cut','env','old'],['seed','level','cap','cut','env','old']):assert np.array_equal(p[a],r[b]),(k,b)
    for name,_,_,n in w:
        a=y['water.'+name];assert a.shape==(4,n,14)
        assert np.array_equal(a[...,4],np.broadcast_to(np.array([0,4,7,2])[:,None],(4,n)))
        assert np.all(a[:,:,:4]==a[0,:,:4]) and np.all(abs(a[:,:,13])<=1024)
    q=np.concatenate([y[k].ravel() for k in matrices])
    assert np.array_equal(q['R'],np.maximum(q['final_e']-41000,0))
    assert np.array_equal(q['early']+q['late'],q['final_e']-41000)
    assert np.array_equal(q['income']+q['loss'],q['absorbed'])
    assert np.array_equal(q['absorbed'],sum(q[f'draw{i}'] for i in range(1,7)))
    assert np.all(q['terminal_n']==q['divs']-q['deaths']+1)
    assert np.all(q['peak']<=q['cap']) and np.all(q['ports']<=q['ticks']*8)
    assert (q['cells']==q['hidden']+q['ports']).all()
    assert (q['cells']==sum(q[f'blockN{i}'] for i in range(1,9))).all()
    assert np.all(q['alive']==(q['final_e']>0))
    assert np.array_equal(q['final_e'],q['blockE24'])
    assert np.all(q['max_force']<=416)
    assert np.all(q['conduct']<=q['back']) and np.all(q['trace']<=q['back'])
    assert not q['vol_resid'].any() and not any(q[f'chemical{i}'].any() for i in range(1,7))
    return dict(rows=len(q),water_rows=sum(4*v[3] for v in w),ticks=int(q['ticks'].sum()),balanced_steps=len(q)*768,
        water_residual=0,solute_residuals=[0]*6,force=int(q['max_force'].max()),peak=int(q['peak'].max()))

import runtime
from pathlib import Path
import ctypes as ct,json,subprocess
import numpy as np
from gpu_engine import wp,init,Brain,train_go
T=500
def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)
def genes():
    rng=np.random.default_rng(60000)
    g=np.zeros((4,72),'f')
    g[:,:56]=rng.normal(0,.35,60)[np.r_[0:52,56:60]]
    q,u=np.linalg.qr(np.eye(2)+rng.normal(0,.6,(2,2)))
    q*=np.sign(np.diag(u))
    if np.linalg.det(q)<0:q[:,1]*=-1
    g[:,56:60]=2*np.arctanh(.625*q.ravel())
    g[:,60:66]=2*np.arctanh(np.clip(rng.normal(0,.30,(2,3)),-.85,.85).ravel())
    g[:,66:68]=.5
    extra=np.random.default_rng(61000).normal(0,.35,3)
    g[:,68:70]=extra[:2]
    g[2:,70]=extra[2]
    return g
def fixture(n):
    rng=np.random.default_rng(347+n)
    x=rng.normal(size=(T,116)).astype('f')
    x[:,:3*n+14]*=.2
    # No morphology data for the 24-channel test. Only training-hand velocity samples.
    x[:,3*n:3*n+6]=np.load('raw/native%d.npz'%(20 if n==20 else 16))['log'][0,400:2400:4,:6]
    x[:,110:]=train_go()[np.arange(T)*12]
    return x.astype('d')
def tests(g,lib):
    lib.silent.restype=ct.c_double
    result={}
    raw=dict(dna=g)
    cases=[(a,c) for a in range(4) for c in ([8] if a<2 else [4,8,16,32,64])]
    for a in range(4):
        lib.algebra(a,ptr(g[a]))
    sums=[lib.silent(3,ptr(g[3]),k) for k in [8,16,32,64]]
    B=lib.silent(1,ptr(g[1]),8)
    result.update(local_total=sums,B_total=B,spread=float(np.ptp(sums)),odd_trials_per_arm=100000,odd=0,drift=0,silent=0,
                  v_full_state_cpu=0,v_full_state_gpu=0,ticks=T,permutations_per_case=48,groups=[])
    for n in (16,20,24):
        x=fixture(n)
        raw[f'x{n}']=x
        gold=[]
        idx,caps=np.repeat(np.array(cases),3,axis=0).T
        N=len(cases)
        for a,cap in cases:
            def trace(data,audit=0):
                out=np.zeros((T,38))
                lib.trace(a,n,T,cap,ptr(g[a]),ptr(data),ptr(out),audit)
                assert np.isfinite(out).all()
                return out
            base=trace(x,1)
            gold.append(base)
            rng=np.random.default_rng(916+n)
            perm=0.
            for i in range(48):
                p=rng.permutation(n)
                data=x.copy()
                data[:,:3*n]=x[:,:3*n].reshape(T,3,n)[:,:,p].reshape(T,-1)
                data[:,86:86+n]=x[:,86+p]
                perm=max(perm,float(abs(trace(data)[:,:n]-base[:,p]).max()))
            scale={}
            for factor in [.1,10.]:
                d=x.copy()
                d[:,3*n:3*n+6]*=factor
                d[:,110:]*=factor
                u=trace(d)
                scale[str(factor)]=[float(np.linalg.norm(u[:,l:h]-base[:,l:h])/np.linalg.norm(base[:,l:h])) for l,h in [(24,30),(30,36),(36,37)]]
            result['groups'].append(dict(arm='ABCD'[a],M=cap,n=n,perm=perm,scale_relL2_self_target_E=scale))
        raw[f'cpu{n}']=np.array(gold)
        print('CPU',n,flush=True)
    return result,raw,cases
def gpu(result,raw,cases):
    init()
    idx,caps=np.repeat(np.array(cases),3,axis=0).T
    N=len(cases)
    for ii,n in enumerate([16,20,24]):
        b=Brain(3*N,n,'hand',64)
        b.birth(raw['dna'][idx],idx,caps)
        b.flags.fill_(1)
        out=np.empty((N,T,n+1),'f')
        for t,d in enumerate(raw[f'x{n}'].astype('f')):
            cmd=np.repeat(np.r_[d[110:],np.float32(0)][:,None],3*N,1)
            cmd[6]=np.tile([0,1000,-1000],N)
            b.cmd.assign(cmd)
            b.x.assign(np.repeat(d[:3*n+14,None],3*N,1))
            b.eps.assign(np.repeat(d[86:86+n,None],3*N,1))
            b.tick()
            for key in ['out','cost','work','ch','cen','osc','h','syn','agc','f','energy','b']:
                v=getattr(b,key).numpy().reshape(-1,N,3)
                assert np.isfinite(v).all() and (v==v[:,:,:1]).all(),key
            out[:,t,:n]=b.out.numpy()[:,::3].T
            out[:,t,n]=b.h.numpy()[7,::3]
        raw[f'gpu{n}']=out
        for i,base in enumerate(raw[f'cpu{n}']):
            result['groups'][ii*N+i].update(max_abs_action=float(abs(out[i,:,:n]-base[:,:n]).max()),
                active_mismatch=int((out[i,:,n]!=base[:,37]).sum()),active_max=int(base[:,37].max()))
        print('GPU',n,flush=True)
if __name__=='__main__':
    subprocess.run(['bash','build.sh','tests','gates'],check=True)
    result,raw,cases=tests(genes(),ct.CDLL(str(runtime.ROOT/'tmp/gates.so')))
    gpu(result,raw,cases)
    np.savez_compressed('raw/math.npz',**raw)
    Path('results/math.json').write_text(json.dumps(result,indent=2))

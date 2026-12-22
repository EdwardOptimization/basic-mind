"""Independent calculations from saved observations, without analysis or training imports."""
import runtime
import csv
from pathlib import Path
import hashlib
import numpy as np

def sensors(data,n):
    a=data[:,[3*n+7,3*n+8,3*n+6]]
    b=data[:,62:65]
    ms=np.empty((256,6))
    x=np.column_stack([a,b])
    ms[0]=x[0]**2
    for t in range(1,256):
        ms[t]=ms[t-1]+.005*(x[t]**2-ms[t-1])
    r=np.sign(x)*np.log1p(np.abs(x)/(np.sqrt(ms)+1.e-7))
    return {'self':.20*r[:,:3], 'target':.45*r[:,3:],
            'E':np.sqrt(np.mean((r[:,3:]-r[:,:3])**2,axis=1))}

def scale_check(g,fixture):
    worst={}
    for n in (6,8,12):
        x=fixture(n)
        ref=sensors(x,n)
        for teacher in (True,False):
            for factor in (.1,10.):
                data=x.copy()
                data[:,62:65]*=factor
                if not teacher:data[:,[3*n+7,3*n+8,3*n+6]]*=factor
                changed=sensors(data,n)
                for name,v in ref.items():
                    if teacher and name=='self':continue
                    group={'E':'teacher_E','target':'teacher_f'}[name] if teacher else name
                    for part,sl in [('after_first',slice(1,None)),('full',slice(None)),('tick0',slice(0,1))]:
                        den=np.linalg.norm(v[sl])
                        num=np.linalg.norm(v[sl]-changed[name][sl])
                        if den==0:assert num==0
                        e=num/den if den else 0.
                        for a in 'CD':
                            row,=[r for r in g['arms'][a]['scaling'] if r['n']==n and r['group']==group and r['factor']==factor]
                            assert abs(row[part]-e)<1.e-13
                        if part=='after_first':
                            assert e<.02
                            worst[group]=max(worst.get(group,0.),e)
    print('Independent sensor errors',worst)

def check_source():
    # Revert the two literals in memory and require the original S2-I1 source digests.
    for file,new,old,sha in [
        ('brain.hpp','std::sqrt(ms) + 1e-7','std::sqrt(ms)+1e-5','6817693fe6985bfd5b4f0196b63273f77cf72e39aaa9504f2c9d82497c46acad'),
        ('warp_brain.py','wp.sqrt(ms) + 1.0e-7','wp.sqrt(ms)+0.00001','5d7741620bccaa1f2ea2332738007093eac4849c8cca0b78adeb597d60047e15')]:
        src=Path(file).read_bytes()
        assert src.count(new.encode())==1
        assert hashlib.sha256(src.replace(new.encode(),old.encode())).hexdigest()==sha
    assert hashlib.sha256(Path('reference.hpp').read_bytes()).hexdigest()=='d8d272832e350f5ec9e9e48bee666edf087bdee0bffd070a332d9f1b2cf54a97'

def unpack(P,lib):
    # Loop separately over each environment. Derive the ten primary outcomes
    # from seconds, probe means and body-specific tests.
    order=[[(j+k)%8 for k in range(8)] for j in range(32)]
    for h in (0,4):
        assert all(sum(c in s[h:h+4] for s in order)==16 for c in range(8))
    out={k:np.zeros((12,32,5)) for k in
         'imit_cos imit_rel_err imit_rel_pass imit_pass imit_yaw_cos waypoint_pass spin_cos'.split()}
    for a in range(12):
        scale=1 if a<8 else (.5 if a<10 else 2.)
        z=(lib.astype('d')*scale/[.2,.2,.8]).reshape(8,10,50,3).mean(2)
        z/=np.maximum(1,np.linalg.norm(z,axis=2,keepdims=True)/3)
        for s,b in np.ndindex(32,5):
            p=P[a,s,b]
            y=z[order[s]]
            obs=p[98:].reshape(8,10,4)
            x=obs[:,:,:3]
            up=(obs[:,:,3]==1).all(1)
            def length(t):return np.sqrt((t*t).sum(-1))
            def unit(t):return t/(.15+np.sqrt(np.sum(t*t)/80))
            rel=length(unit(x)-unit(y)).mean(1)
            raw=length(x-y).mean(1)
            den=length(x)*length(y)
            dots=np.divide((x*y).sum(2),den,out=np.zeros_like(den),where=den>0)
            co=np.array([v[d>.15].mean() for d,v in zip(length(y),dots)])
            ok=up&(co>=.5)
            yaw=np.isin(order[s],[2,3,6,7])
            def center(t):
                v=t[yaw,:,2].ravel()
                return v-v.mean()
            u,v=center(x),center(y)
            div=np.linalg.norm(u)*np.linalg.norm(v)
            spin=[]
            for i,sign in [(4,1),(5,-1)]:
                xyz=p[7*i:7*i+3]
                spin.append(sign*xyz[2]/np.linalg.norm(xyz) if xyz.any() else 0.)
            values=[co.mean(),rel.mean(),np.mean(ok&(rel<=.75)),np.mean(ok&(raw<=.85)),
                    u@v/div if div else 0.,float(p[42]>=40 and p[44]>0),np.mean(spin)]
            for k,v in zip(out,values):out[k][a,s,b]=v
    seed={k:a.mean(2) for k,a in out.items()}
    for body,b,k in [('Crawler6',3,'imit_cos'),('Hex12',4,'imit_cos'),('Hex12',4,'imit_rel_pass')]:
        seed[body+'_'+k]=out[k][:,:,b]
    return seed

def inspect_probe(P,lib,seed):
    second=unpack(P,lib)
    assert len(second)==10
    err=max(abs(seed[k]-v).max() for k,v in second.items())
    assert err<1e-12,err
    print('Independent primary metric reconstruction. Max deviation',err)

def check_gradient(scores,noise,pg,g):
    grad=np.empty_like(pg.mean)
    for a,r in np.ndindex(4,2):
        y=scores[a,r]
        x=np.sort(y)
        rank=(np.searchsorted(x,y,'left')+np.searchsorted(x,y,'right')-1)*.5
        grad[a,r]=(rank/255-.5)@noise[a,r]/256
    m=.9*pg.m+.1*grad
    v=.999*pg.v+.001*grad**2
    return pg.mean+.08*m/(1-.9**g)/(np.sqrt(v/(1-.999**g))+1e-8)

"""Reconstruct from stored per-body fitness without importing the training optimizer."""
import numpy as np, hashlib
from pathlib import Path

def updates(limit=100):
    cell=np.fromfile('raw/phi.bin','<f4').astype(float)
    state=[(np.random.default_rng(s),np.zeros(48),np.full(48,.28),np.zeros(48)) for s in (101,202,303)*2]
    candidates=[]
    def digest(x):return hashlib.sha256(x.tobytes()).digest()
    elapsed=0.
    for gen in range(1,limit+1):
        with np.load(f'raw/g{gen:02d}.npz') as r:
            assert np.array_equal(r['seeds'],np.arange(4)+100000+gen*4)
            assert r['checks']==2*6*384*4*12000
            assert (r['peaks'][:,0]<=24*9216).all() and (r['peaks'][:,1]<160).all() and (r['peaks'][:,2]<24).all()
            assert elapsed<r['seconds']<4200
            elapsed=float(r['seconds'])
            scores=np.add(*r['s'])*.5
            assert scores.shape==(6,384) and np.isfinite(scores).all() and digest(scores)==r['fitness'].tobytes()
            populations=[];centres=[];winners=[]
            for line,(rng,mu,sigma,vel) in enumerate(state):
                if gen==26:
                    mu=np.concatenate([cell,mu])
                    sigma=np.r_[np.full(40,.03),sigma]
                    vel=np.r_[np.zeros(40),vel]
                eps=rng.standard_normal((192,len(mu)))
                perturb=eps*sigma
                pop=np.stack([mu+perturb,mu-perturb],1).reshape(384,-1).clip(-4.5,4.5)
                if gen<=25:pop=np.c_[np.broadcast_to(cell,(384,40)),pop]
                populations.append(pop.astype('f'))
                ranks=np.argsort(scores[line],kind='stable').argsort()
                u=np.linspace(-.5,.5,384)[ranks]
                # Preserve operand grouping for a binary comparison.
                grad=((.5*(u[::2]-u[1::2]))[:,None]*perturb).mean(0)
                size=np.linalg.norm(grad)
                if size>1e-12:
                    vel=.85*vel+.16*(grad/size)
                    speed=np.linalg.norm(vel)
                    if speed>.24:vel*=.24/speed
                    mu=(mu+vel).clip(-4.5,4.5)
                curvature=(.5*(u[::2]+u[1::2])-u.mean())[:,None]
                delta=(curvature*((eps**2-1)/sigma)).mean(0)
                sigma=sigma*np.exp(.08*np.tanh(delta))
                sigma[-48:]=sigma[-48:].clip(.025,.65)
                if gen>=26:sigma[:40]=sigma[:40].clip(.005,.08)
                assert np.r_[mu,sigma,vel].tobytes()==r['state'][line].tobytes(),(gen,line)
                state[line]=rng,mu,sigma,vel
                centres.append(mu if gen>=26 else np.r_[cell,mu])
                winners.append(populations[-1][np.argmax(scores[line])])
            assert digest(np.array(populations))==r['dna'].tobytes()
            if gen in [25,40,55,70,85,100]:candidates.extend([centres,winners])
    if candidates:return np.array(candidates,'f').transpose(1,0,2).copy()

def check_selection(pool):
    with np.load('raw/selection.npz') as r:
        x=r['x']
        assert pool.tobytes()==r['pool'].tobytes()
        axis=x[...,10:16].reshape(*x.shape[:-1],3,2).mean(-1)
        k=.25*axis.mean(-1)+.75*np.cbrt(axis.clip(0).prod(-1))
        np.testing.assert_allclose(k,x[...,0],rtol=1e-12,atol=1e-15)
        v=k*(.15+.85*np.exp(-12.*x[...,1]))
        bonus=.30*(np.tanh(np.maximum(0,x[...,6])/40)+np.tanh(np.maximum(0,x[...,7])/25))
        fit=((v+v.clip(0)*bonus+.75*x[...,4])*x[...,2]**3).mean((0,2)).reshape(6,12)
        np.testing.assert_allclose(fit,r['fit'],rtol=1e-12,atol=1e-15)
        for i,winner in enumerate(fit.argmax(1)):
            path='raw/'+'AB'[i//3]+str((1+i%3)*101)+'.bin'
            assert pool[i,winner].tobytes()==Path(path).read_bytes()

def exact(d):
    from scipy.stats import rankdata
    d=d[d!=0]
    ranks=np.rint(2*rankdata(abs(d))).astype(int)
    distribution=np.array([1],np.int64)
    for a in ranks:
        distribution=np.pad(distribution,(0,a))+np.pad(distribution,(a,0))
    w=min(ranks[d>0].sum(),ranks[d<0].sum())
    return len(d),w/2,min(1.,2*distribution[:w+1].sum()/(2**len(d)))

def check_stats(bodies):
    import csv
    rows=list(csv.DictReader(open('results/paired_holm.csv')))
    assert len(rows)==72
    ps=[]
    for body in bodies:
        with np.load('raw/exam_'+body+'.npz') as r:
            x,y=r['plastic'],r['noheal']
            values={k:x[:,:,i]*scale for k,i,scale in [('K',0,1000),('stop',1,1000),('drop',6,1),('lift',7,1)]}
            for key,idx in [('inj_DiD',3),('re_DiD',24)]:
                values[key]=1000*(np.diff(x[:,:,idx:idx+2],axis=2)-np.diff(y[:,:,idx:idx+2],axis=2))[:,:,0]
            for k in ('heavy','slope'):values[k]=1000*r[k][:,:,0]
            tests={}
            for k,v in values.items():
                if k!='re_DiD':tests['B-A/'+k]=v[3:]-v[:3]
            for arm,idx in [('A',slice(3)),('B',slice(3,None))]:
                tests[arm+'/lift-neutral']=values['lift'][idx]-r['neutral'][idx,:,7]
                for k in ['inj_DiD','re_DiD']:tests[arm+'/'+k]=values[k][idx]
                for k in ['heavy','slope']:tests[arm+'/'+k+'-K']=values[k][idx]-values['K'][idx]
            for k in ('noplastic','wrong','double','off'):tests['B/K-'+k]=values['K'][3:]-1000*r[k][:,:,0]
            tests['B/fwd_r']=x[3:,:,16]
            tests['B/inv_r']=x[3:,:,17]
            tests['B/jump']=np.diff(r['cut'][:,:,20:22],axis=2)[:,:,0]-np.diff(r['sham'][:,:,20:22],axis=2)[:,:,0]
            for row in rows:
                if row['body']!=body:continue
                v=tests.pop(row['endpoint']).mean(0)
                assert int(row['worlds'])==len(v)==32
                assert (float(row['mean']),float(row['median']))==(v.mean(),np.median(v))
                result=exact(v)
                assert result==tuple(float(row[k]) for k in ('nonzero','W','p_exact'))
                ps.append((result[-1],row))
            assert not tests
    ps.sort(key=lambda t:t[0])
    corrected=np.minimum(1,np.maximum.accumulate(np.arange(len(ps),0,-1)*np.array([p for p,row in ps])))
    for p,(_,row) in zip(corrected,ps):
        assert float(row['p_Holm'])==p and int(row['reject'])==int(p<=.05)

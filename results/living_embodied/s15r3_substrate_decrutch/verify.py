#!/usr/bin/env python3
"""Independent reconstruction. Rebuild native kernels, reverse job order and regenerate streams.
The original trial is never rewritten on subsequent verification."""
import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
exe=Path.cwd().parents[2]/'.venvs/gpu_physics/bin/python'
if Path(sys.prefix).resolve()!=exe.parent.parent.resolve():
    os.execv(str(exe),[str(exe),'-B','verify.py',*sys.argv[1:]])
import runtime
import numpy as np
import ctypes as ct, csv, json, hashlib, subprocess, time, math, tempfile
from datetime import datetime,timezone

if not __debug__: raise RuntimeError("assertions required")
def check(name):
    subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def close(x,y,tol=2e-12):
    np.testing.assert_allclose(x,y,rtol=tol,atol=tol,equal_nan=False)
def utc():return datetime.now(timezone.utc).isoformat()

def evolution():
    tm=read('raw/timing.json')
    assert len(tm['gens'])==60 and 'RTX 5080' in tm['device'] and tm['L']==180
    peak={}
    for name,W,limit in [('quad',12288,48),('crawler',4096,40)]:
        errors=np.asarray([g[name] for g in tm['gens']])
        assert errors.shape==(60,7) and (errors[:,0]==W).all()
        assert not errors[:,3:6].any()
        assert (errors[:,1]<=6*W).all() and (errors[:,2]<=limit).all()
        assert (errors[:,1:3]>0).all()
        peak[name]=dict(contact_max=int(errors[:,1].max()),constraint_max=int(errors[:,2].max()),
                         solver_limit_worlds=int(errors[:,6].sum()),overflow=0,broken_checks=0)
    raw=np.load('raw/evolution.npz')
    hist=raw['hist']
    assert hist.shape==(60,4,4,2,256,2,3) and np.isfinite(hist).all()
    assert np.min(hist)>=0 and hist[...,0].max()<=2 and hist[...,2].max()<=.215**2+.00001
    assert hist[:,:,::2,...,2].min()>=.012**2-1e-7
    ev=rows('evolution')
    assert len(ev)==480
    candidates=np.empty((4,2,4,60),dtype='f')
    for rep in range(2):
        rg=np.random.Generator(np.random.PCG64(60000+rep))
        mu=np.repeat(rg.normal(0,.35,(1,60)),4,0)
        m=np.zeros_like(mu);v=m.copy()
        best=np.full(4,-np.inf)
        origin=np.zeros((4,2),int)
        for t in range(60):
            g=t+1
            assert tm['gens'][t]['gen']==g and tm['gens'][t]['L']==180
            perturb=rg.standard_normal((128,60))
            z=np.vstack((perturb,-perturb))
            sd=.35-.25*t/59
            for a in range(4):
                x=(mu[a]+sd*z).astype('f')
                h=hist[t,:,a,rep].astype('d')
                y=2*(h[...,0]+h[...,1]).mean((0,2))
                r=ev[8*t+2*a+rep]
                assert (int(r['gen']),r['arm'],int(r['rep']),int(r['L']))==(t,'ABCD'[a],rep,180)
                close([float(r[k]) for k in ('search_sigma','mean','best','U','K','seconds','Msteps_s')],
                    [sd,y.mean(),y.max(),h[...,0].mean(),h[...,1].mean(),tm['gens'][t]['seconds'],tm['gens'][t]['Msteps_s']])
                i=int(np.argmax(y)); assert i==int(r['champion_draw'])
                b=2*np.tanh(x.astype('d')/2)
                gate=lambda w:1/(1+np.exp(-2*w))
                p=gate(b[:,52]-.26);rad=.5+.95*p if a%2 else 1.035+.39*p
                mix=.53+.465*gate(.54+b[:,54]);angle=.19+.65*gate(b[:,53]-.15)
                lin=np.abs(1-mix+mix*rad*np.exp(1j*angle))
                close([float(r[k]) for k in ('mean_radius','champion_radius','fraction_gt1','mean_sigma',
                        'champion_sigma','fraction_linear_gt1','mean_linear')],
                      [rad.mean(),rad[i],(rad>1).mean(),np.sqrt(h[...,2].mean()),
                       np.sqrt(h[:,i,:,2].mean()),(lin>1).mean(),lin.mean()])
                if g>=31 and y[i]>best[a]:
                    best[a]=y[i];origin[a]=g,i;candidates[a,rep,3]=x[i]
                # Independent midranks, no np.unique or training code.
                sort=np.sort(y)
                ranks=(np.searchsorted(sort,y)+np.searchsorted(sort,y,side='right')-1)*.5/255-.5
                grad=ranks@z/256
                m[a]=.9*m[a]+.1*grad
                v[a]=.999*v[a]+.001*grad**2
                mu[a]+=.08*m[a]/(1-.9**g)/(np.sqrt(v[a]/(1-.999**g))+1e-8)
                close(mu[a],raw['means'][t,a,rep])
                if g in (40,50,60):candidates[a,rep,g//10-4]=mu[a]
        np.testing.assert_array_equal(origin,raw['origin'][:,rep])
    np.testing.assert_array_equal(candidates,raw['candidates'])
    return candidates.reshape(4,8,60),dict(peak=peak,device=tm['device'],seconds=tm['evolution_s'],
              lives=983040,substeps=983040*36000,generations=60,genetics_reconstructed=True,
              finite=True,first_last_audited=True)

def inputs(seed,exam):
    gen=lambda off:np.random.Generator(np.random.PCG64(seed+off))
    eps=gen(20000).standard_normal((16500,62));eps[:,:50]*=.005
    wind=gen(40000).standard_normal((330,3))*[.2,.2,.05]
    goals=np.zeros((2048,2))
    if exam:
        eps[1000:2000,:50]*=10;wind[20:40]*=10
        theta=gen(70000).uniform(-np.pi,np.pi,2048)
        goals[:,0]=np.cos(theta);goals[:,1]=np.sin(theta)
    rg=gen(90000)
    cmd=rg.standard_normal((55,3))
    cmd*=(1.2*np.cbrt(rg.random(55))/np.linalg.norm(cmd,axis=1))[:,None]
    return eps,wind,cmd,goals

def observer(rec,scores):
    n=len(rec)
    z=rec[...,:3];up=rec[...,3];cmd=rec[...,11:14]
    assert np.isin(up,[0,1]).all() and (rec[...,10]==1).all()
    assert (np.linalg.norm(z,axis=-1)<=3.00000000001).all()
    assert (np.linalg.norm(cmd,axis=-1)<=1.20000000001).all()
    resp=up*np.exp(-np.sum((z-cmd)**2,axis=2)/.245)
    rho=np.zeros_like(up);V=np.zeros_like(up)
    points=np.full((n,24,3),1e6);points[:,0]=0
    size=np.ones(n,int)
    for t in range(330):
        rho[:,t]=.9*rho[:,t-1]+.1*resp[:,t]
        dist=np.sum((points-z[:,t,None])**2,axis=2)
        take=np.flatnonzero((size<24)&(up[:,t]>0)&(dist.min(1)>.1225))
        points[take,size[take]]=z[take,t]
        size[take]+=1
        assert (rec[:,t,6]==size).all()
        V[:,t]=V[:,t-1]
        if take.size:
            p=points[take];keep=np.arange(24)[None,:,None]<size[take,None,None]
            mean=(keep*p).sum(1)/size[take,None]
            centered=(p-mean[:,None])*keep
            mat=np.eye(3)+centered.transpose(0,2,1)@centered/(size[take,None,None]*.1225)
            V[take,t]=.5*np.log2(np.linalg.det(mat))
    close(rho,rec[...,4]);close(rho,rec[...,14]);close(V,rec[...,5])
    close(scores[:,0],up.mean(1)+up.min(1));close(scores[:,1],(rho[:,165:]*V[:,165:]).mean(1))
    assert not scores[:,2].any()

def replay(lib,genes,exam):
    start=time.monotonic()
    if exam:
        check('frozen');check('stage2')
    tag='blind' if exam else 'selection'
    seeds=range(8101,8133) if exam else range(8217,8225)
    data=[np.stack(arr) for arr in zip(*(inputs(s,exam) for s in seeds))]
    shape=(6,32,5) if exam else (4,8,8,4)
    jobs=[]
    for key in np.ndindex(shape):
        arm=key[0];seed,field=key[-2:]
        a=(0,1,2,3,0,3)[arm]
        jobs.append((a,field,a if exam else arm*8+key[1],seed,int(arm>=4)))
    jobs=np.asarray(jobs[::-1],dtype=np.int32)
    n=len(jobs)
    sco=np.zeros((n,4));rec=np.zeros((n,330,15));pro=np.zeros((n,48));tic=np.zeros((n,20700 if exam else 16500))
    assert genes.dtype==np.float32 and genes.flags.c_contiguous
    arrays=[jobs,genes,*data,sco,rec,pro,tic]
    assert all(a.flags.c_contiguous for a in arrays)
    lib.evaluate(int(exam),n,*[ct.c_void_p(a.ctypes.data) for a in arrays])
    original=read('raw/'+tag+'.json')
    for arr in (sco,rec,pro,tic):assert np.isfinite(arr).all()
    assert original['sha']==[sha(x[::-1]) for x in [sco,rec,pro]]
    assert np.array_equal(rec[...,11:14],data[2][jobs[:,3]].repeat(6,axis=1))
    observer(rec,sco)
    restore=lambda a:np.ascontiguousarray(a[::-1]).reshape(*shape,*a.shape[1:])
    s,r,p,t=map(restore,(sco,rec,pro,tic))
    stored=np.load('raw/'+tag+'.npz')
    assert np.array_equal(stored['scores'],s)
    stages=[('life',0,16500)]
    if exam:
        assert np.array_equal(stored['rec'],r.astype('f')) and np.array_equal(stored['probe'],p)
        assert np.array_equal(r[[0,3],:,:,:60],r[4:,:,:,:60])
        count=np.array([2,2,0,2,4])
        for out,duration in [(s[...,3],240),(p[...,46],24),(p[...,47],30)]:
            assert (out==duration*200*count).all()
        d=p[...,:42].reshape(6,32,5,6,7)
        target=np.eye(3).repeat(2,0);target[1::2]*=-1
        z=d[...,:3];norm=np.linalg.norm(z,axis=-1)
        close(d[...,3],(z*target).sum(-1)/np.where(norm==0,1,norm))
        close(d[...,4],np.linalg.norm(z-target,axis=-1))
        assert (d[...,6]==((d[...,5]>0)&(d[...,4]<=.45))).all()
        assert (p[...,45]==((p[...,44]>0)&(p[...,42]>=40))).all()
        assert (p[...,43]>=0).all() and (p[...,43]%1==0).all()
        stages.extend([('recall',16500,17700),('waypoint',17700,20700)])
    else:
        assert not s[...,3].any() and not p.any()
        assert np.array_equal(r[...,0,:,:],r[...,1,:,:]) and np.array_equal(r[...,0,:,:],r[...,2,:,:])
    latency={k:np.percentile(t[...,lo:hi],99,axis=tuple(range(1,len(shape)-1))+(-1,)).tolist() for k,lo,hi in stages}
    max99=max(np.max(arr) for group in (latency,original['p99_ms']) for arr in group.values())
    assert 0<max99<.2
    torque=int(s[...,3].sum()+p[...,46:].sum())
    assert torque==original['checks']
    audit=dict(lives=n,seconds=time.monotonic()-start,sha_match=True,checks=torque,torque_max=0.,
               p99_ms=latency,max_original_and_replay_p99_ms=max99)
    print(tag,n,'bit-identical; p99 max',max99,flush=True)
    return s,r,p,audit

def verify_winners(panel,scores):
    val=(2*scores[...,0]+2*scores[...,1]).mean(axis=(2,3))
    selected=rows('selection'); assert len(selected)==32
    origin=np.load('raw/evolution.npz')['origin']
    lock=Path('LOCK.md').read_text()
    genes=[]
    for a,letter in enumerate('ABCD'):
        winner=val[a].argmax()
        for j in range(8):
            r=selected[a*8+j]
            g,i=(40+(j%4)*10,-1) if j%4<3 else origin[a,j//4]
            assert r['arm']==letter and int(r['index'])==j and int(r['frozen'])==(j==winner)
            assert int(r['gen'])==g and int(r['rep'])==j//4 and int(r['draw'])==i
            close([float(r[k]) for k in ('score','mean_U','mean_K')],[val[a,j],*scores[a,j,...,:2].mean((0,1))])
        champ=np.load('raw/arm'+letter+'.npz');dna=champ['dna']
        assert dna.nbytes==240 and dna.dtype==np.float32 and dna.shape==(60,)
        assert winner==champ['index'] and np.array_equal(dna,panel[a,winner]) and sha(dna) in lock
        genes.append(dna)
    assert len(set(sha(g) for g in genes))==4
    return np.stack(genes)

def independent_wilcoxon(x):
    # Enumerate the two halves of the sign distribution, independent of polynomial DP.
    y=[float(i) for i in x if i!=0]
    a=sorted(abs(t) for t in y)
    ranks=[1+a.index(abs(t))+len(a)-a[::-1].index(abs(t)) for t in y]
    pos=sum(r for r,t in zip(ranks,y) if t>0);neg=sum(ranks)-pos
    def subsets(weights):
        arr=np.zeros(1,dtype='i')
        for w in weights:arr=np.concatenate([arr,arr+w])
        return arr
    m=len(y)//2
    left=subsets(ranks[:m]);right=np.sort(subsets(ranks[m:]))
    tail=int(np.searchsorted(right,min(pos,neg)-left,side='right').sum())
    return len(y),pos/2,neg/2,min(1,math.ldexp(tail*2,-len(y)))

def statistics(r,p):
    rec=p[...,:42].reshape(6,32,5,6,7)
    sig=r[...,7]
    before=sig[...,50:60].mean(-1).mean(-1)
    assert before.min()>0
    metrics=dict(hit6=(np.count_nonzero(rec[...,6],axis=(2,3)),30),
        cos6=(rec[...,3].mean((2,3)),1),waypoint_pass=(np.count_nonzero(p[...,45],axis=2),5),
        waypoint_mm_s=(p[...,42].mean(2),1),Hex12_pass=(p[:,:,4,45],1),
        upright=(np.count_nonzero(r[...,3],axis=(2,3)),1650),
        storm_survival=(np.all(r[...,20:40,3]>0,axis=-1).sum(2),5),
        K_obs_270=((r[...,269,4]*r[...,269,5]).mean(2),1),
        wake_ratio=(sig[...,60:70].mean(-1).mean(-1)/before,1),
        quiet_ratio=(sig[...,:10].mean(-1).mean(-1)/before,1))
    rows0=rows('paired_holm')
    assert len(rows0)==100
    table={(r['metric'],r['contrast']):r for r in rows0}
    summary=read('results/summary.json')
    checked=[]
    for key,(X,k) in metrics.items():
        for i,arm in enumerate(['A','B','C','D','A-NoPlastic','D-NoPlastic']):
            close(summary['arms'][arm][key],X[i].mean()/k)
        A,B,C,D,E,F=X.astype('d')
        ds={'Emergent-Move':(B+D-A-C)/2,'NoPhysicsConst':(C+D-A-B)/2,'Interaction':(D-C)-(B-A),
            'B-A':B-A,'C-A':C-A,'D-A':D-A,'D-B':D-B,'D-C':D-C,'A-A_NoPlastic':A-E,'D-D_NoPlastic':D-F}
        for label,x in ds.items():
            row=table[key,label];assert int(row['n'])==32
            x=x/k
            n,wp,wm,prob=independent_wilcoxon(x)
            close([x.mean(),np.median(x)],[float(row['mean_diff']),float(row['median_diff'])])
            assert [n,wp,wm,prob]==[float(row[c]) for c in ('n_nonzero','W_plus','W_minus','p')],(key,label,prob,row)
            checked.append((prob,row))
    ordered=sorted(checked,key=lambda item:item[0])
    adjusted=np.minimum(1,np.maximum.accumulate([k*q[0] for k,q in zip(range(100,0,-1),ordered)]))
    for adj,(_,row) in zip(adjusted,ordered):
        assert adj==float(row['p_holm']) and (adj<=.05)==int(row['reject'])
    from analysis import analyze
    with tempfile.TemporaryDirectory(dir='tmp') as tmp:
        analyze(r,p,tmp)
        for path in Path(tmp).iterdir():
            assert path.read_bytes()==Path('results',path.name).read_bytes(),path
    return dict(family=100,exact=True,significant=int((adjusted<=.05).sum()),paired_n=32)

def main():
    start=utc()
    for name in ['sources','initial','training','native','frozen','stage2']:check(name)
    final=Path('checksums.sha256').exists()
    if final:check('checksums')
    panel,gpu=evolution()
    tag='tmp/replay_'+str(os.getpid())
    subprocess.run(['bash','build.sh','native',Path(tag).name],check=True)
    lib=ct.CDLL(str(Path(tag+'.so').absolute()))
    s,_,_,sel=replay(lib,panel,False)
    genes=verify_winners(panel,s)
    _,r,p,exam=replay(lib,genes,True)
    stats=statistics(r,p)
    from preflight import tests,fresh
    parity={}
    for key,gs in [('preflight',fresh()),('champions',genes)]:
        audit=tests(gs,'verify_'+key)
        old=read('raw/'+key+'.json')
        assert audit['disconnect']==old['disconnect']
        for new,orig in zip(audit['tests'],old['tests']):
            assert new['arm']==orig['arm'] and new['odd_n']==100000
            assert new['odd_max']==new['zero_max']==0 and new['permutations']==48 and new['mirror_axes']==4
            for n in ['6','8']:
                assert max(new['parity'][n]['max_abs'],orig['parity'][n]['max_abs'])<1e-4
        parity[key]=audit
    for name in ['sources','initial','training','native','frozen','stage2']:check(name)
    from factors import check_factors
    factors=check_factors(lib,genes)
    worst=max(x['max_original_and_replay_p99_ms'] for x in [sel,exam])
    result=dict(engineering='PASS',started=start,finished=utc(),gpu=gpu,selection=sel,blind=exam,
                statistics=stats,parity=parity,factors=factors,slowest_p99_ms=worst,native_threads=32,
                native='MuJoCo 4.2.0 FP64 elliptic',training='mujoco_warp 4.2.0 FP32 pyramidal Newton12',
                native_hashes_bit_identical=True,genes_bytes=[int(g.nbytes) for g in genes])
    if final:
        check('checksums')
        assert read('results/audit.json')['engineering']=='PASS'
    else:
        Path('results/audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('ENGINEERING PASS',stats,'slowest p99 ms',worst,flush=True)
if __name__=='__main__':main()

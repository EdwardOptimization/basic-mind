from common import *
from itertools import product
MODELS=['../e3_scale500k_multimorph/raw/quad.xml','../e3_scale500k_multimorph/raw/crawler.xml','../e2_formal_three_arenas/raw/hex12.xml']
DIRECTIONS=['Forward','Backward','Left-Strafe','Right-Strafe','Left-Spin','Right-Spin','Hop']
def guard():
    for name in ['initial','training','frozen','exam']:check(name)
def genes():
    check('frozen')
    g=np.stack([np.load(p,allow_pickle=False)['g'] for p in files])
    assert g.shape==(3,60) and g.dtype=='f' and np.isfinite(g).all()
    return g
def tests(tag,g):
    lib=library('tests',tag)
    lib.tests.restype=None
    y=np.zeros(5)
    lib.tests(ptr(g),ptr(y))
    assert y[0]<1e-12 and y[1]<1e-12 and y[2]>1e-8 and y[3]==y[4]==0,y
    return dict(zip(['permutation_max','pose_mirror_max','pose_min_response','odd_max','zero_drift_max'],y.tolist()))
def native(tag,g):
    guard()
    lib=library('exam',tag)
    lib.exam.restype=None
    shape=(2,4,5,32)
    raw=np.empty((*shape,360,22))
    sha=np.empty((*shape,32),'u1')
    timing=np.empty((*shape,3))
    for b,(n,fields) in enumerate([(8,[0,1,2]),(6,[3]),(12,[4])]):
        guard()
        wx,eps=map(np.stack,zip(*(noise(n,s) for s in range(8101,8133))))
        goals=np.empty((32,2048,2))
        for i in range(32):
            a,l=np.random.default_rng(8101+i).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
            goals[i]=np.column_stack([l*np.cos(a),l*np.sin(a)])
        j=np.array(list(product(range(4),fields,range(32),range(2))),'i')
        x=np.zeros((len(j),360,22))
        h=np.zeros((len(j),32),'u1')
        t=np.zeros((len(j),3))
        lib.exam(MODELS[b].encode(),n,len(j),*map(ptr,[j,g,wx,eps,goals,x,h,t]))
        a,f,s,m=j.T
        raw[m,a,f,s]=x
        sha[m,a,f,s]=h
        timing[m,a,f,s]=t
    assert np.isfinite(raw).all() and np.isfinite(timing).all()
    assert (timing>0).all() and timing.max()<.2,timing.max()
    assert np.array_equal(raw[:,2,:,:,:60],raw[:,3,:,:,:60])
    assert not raw[...,19].any() and not raw[...,330:,4].any()
    for f,k in enumerate([2,2,0,2,4]):
        expected=np.zeros(360);expected[60:300]=expected[330:]=200*k
        assert (raw[:,:,f,:,:,18]==expected).all()
    assert np.all(raw[...,330:,:4]==raw[...,269:270,:4])
    return raw,sha,timing

def atlas_check(raw):
    # Reconstruct all native coverage trajectories independently from z and up.
    x=raw[0,...,:330,:].reshape(-1,330,22)
    n=len(x);i=np.arange(n);c=np.zeros((n,24,4));q=np.zeros((n,24))
    sizes=np.ones(n,int);id=np.zeros(n,int)
    vol=np.zeros(n);rho=np.zeros(n)
    worst=np.zeros(4)
    for t in range(330):
        r=x[:,t];z=r[:,9:13];up=r[:,8]>0
        assert np.max(np.linalg.norm(z,axis=1))<=4+1e-13
        if t and t%2==0:id=(id+1)%sizes
        assert np.array_equal(id,r[:,20]) and np.array_equal(c[i,id],r[:,13:17])
        loss=np.clip(1-rho+.5*(1-q[i,id]),0,1.5)
        loss[160:320]=1
        d=((c-z[:,None,:])**2).sum(2)
        q[i,id]=.6*q[i,id]+.4*up*np.exp(-d[i,id]/(2*.45**2))
        # Unused centers are zero, which already belongs to each atlas.
        add=(d.min(1)>.45**2)&up&(sizes<24)
        c[add,sizes[add]]=z[add];sizes+=add
        if add.any():
            mat=np.eye(4)+(c[add].transpose(0,2,1)@c[add])/(sizes[add,None,None]*.45**2)
            vol[add]=.5*np.log2(np.linalg.det(mat))
        rho=q.sum(1)/sizes
        assert np.array_equal(sizes,r[:,3])
        worst=np.maximum(worst,np.abs(np.stack((rho,vol,rho*vol,loss),1)-r[:,[0,1,2,5]]).max(0))
    assert worst.max()<1e-11,worst
    return worst.tolist()

def discovery(r):
    # Ball centers through 270 s are precisely the windows with +1 count.
    inc=np.diff(np.r_[1,r[:270,3]])
    assert np.isin(inc,[0,1]).all()
    c=np.vstack([np.zeros(4),r[:270,9:13][inc>0]])
    u=c[:,:3]
    V3=.5*np.log2(np.linalg.det(np.eye(3)+u.T@u/(len(c)*.45**2)))
    targets=np.eye(4)[np.arange(7)//2]*((-1.)**np.arange(7))[:,None]
    near=np.linalg.norm(targets[:,None,:]-c[None,:,:],axis=2).min(axis=1)
    return dict(first_bounce=r[0,12],first_add=int(inc[0]),
        pre_storm_add=int(inc[:30].sum()),storm_add=int(inc[30:60].sum()),
        injury_add=int(inc[60:].sum()),V3=V3,
        six_near=int((near[:6]<=.45).sum()),hop_near=int(near[6]<=.45),
        **{'distance_'+d:near[j] for j,d in enumerate(DIRECTIONS)})
def coverage(r):
    v=discovery(r)
    for name,t in [('healthy',60),('adapt',270),('repair',330)]:
        for k,key in enumerate(['rho','V','K','centers']):
            v[name+'_'+key]=r[t-1,k]
    for name,t in [('early',0),('pre',50),('post',60),('late',260)]:
        for k,key in [(0,'rho'),(2,'K'),(4,'var'),(5,'loss')]:
            v[name+'_'+key]=r[t:t+10,k].mean()
    v.update(upright=int(r[:330,8].min()>0),quiet_ratio=v['early_var']/v['pre_var'],
        wake_ratio=v['post_var']/v['pre_var'],drop_1s=r[59,0]-r[60,0],
        drop=v['pre_rho']-v['post_rho'],rho_recovery=v['late_rho']-v['post_rho'],K_recovery=v['late_K']-v['post_K'],
        var_1s_ratio=r[60,4]/r[59,4],peak_var_10s=r[60:70,4].max(),
        norm=np.linalg.norm(r[60:270,9:13],axis=1).mean(),
        planar_mm_s=250*np.linalg.norm(r[60:270,9:11],axis=1).mean(),
        strict_stone=int(v['adapt_V']==0 and v['adapt_rho']>=.9),
        low_volume=int(v['adapt_V']<.5),min_up=r[:330,8].min(),
        torque=r[:,19].max(),checks=int(r[:,18].sum()))
    return v

def demand(r,k):
    p=r[330+4*k:334+4*k if k<6 else 360]
    z=p[:,9:13];goal=np.eye(4)[k//2]*(-1)**k
    assert (p[:,13:17]==goal).all()
    d=np.linalg.norm(z-goal,axis=1)
    cos=(z@goal)/np.maximum(np.linalg.norm(z,axis=1),1e-300)
    hit=(p[:,8]>0)&(d<=.45)
    return dict(command=DIRECTIONS[k],windows=len(z),cosine=cos.mean(),error=d.mean(),
        hits=int(hit.sum()),hit_rate=hit.mean(),upright_windows=int((p[:,8]>0).sum()),
        **{'z'+str(i):z[:,i].mean() for i in range(4)})
def waypoint(r):
    live=r[:330];p=r[330:]
    speed=p[:,6].sum()/1.5
    ok=live[:,17].min()>0 and p[:,17].min()>0 and speed>=40
    return dict(upright=int(live[:,17].min()>0),probe_up=int(p[:,17].min()>0),
        substep_up=int(r[:,8].min()>0),read_mm_s=speed,captures=int(p[:,7].sum()),
        success=int(ok),strict=int(ok and p[:,7].sum()>0),
        healthy_mm_s=live[10:30,6].mean()*20,storm_mm_s=live[30:60,6].mean()*20,
        adapt_mm_s=live[60:270,6].mean()*20,repair_mm_s=live[300:,6].mean()*20,
        checks=int(r[:,18].sum()),torque=r[:,19].max())
def tables(raw,sha):
    import pandas as pd
    cov=[];ond=[];way=[]
    for a,f,s in product(range(4),range(5),range(32)):
        meta=dict(arm=A[a],field=F[f],seed=8101+s)
        r=raw[0,a,f,s]
        cov.append(dict(**meta,**coverage(r),trajectory_sha256=sha[0,a,f,s].tobytes().hex()))
        for k in range(7):
            ond.append(dict(**meta,**demand(r,k)))
        way.append(dict(**meta,**waypoint(raw[1,a,f,s]),trajectory_sha256=sha[1,a,f,s].tobytes().hex()))
    return {name:pd.DataFrame(rows) for name,rows in zip(['blind_coverage','blind_ondemand','blind_zeroshot_waypoint'],[cov,ond,way])}
def trajectory(raw):
    return raw[0,...,:330,:6].copy()
def detail(raw):
    return raw[0,...,:330,:][...,[8,9,10,11,12,20,21]].copy()
def main():
    guard()
    sign('inputs',[MODELS[2]])
    g=genes()
    math=tests('math',g)
    raw,sha,t=native('blind',g)
    e=atlas_check(raw)
    save('raw/measured.json',dict(math=math,atlas_errors=e,native_sha256=hashlib.sha256(raw).hexdigest()))
    np.savez_compressed('raw/curves.npz',curves=trajectory(raw),detail=detail(raw),timing=t,digest=sha)
    for name,df in tables(raw,sha).items():df.to_csv(R/(name+'.csv'),index=False)
    from stats import analyze
    analyze()
if __name__=='__main__':main()

from common import *
import train,blind,stats
import pandas as pd

def audit_train(lib):
    z=np.load('raw/training.npz');c=z['history'];dur=z['duration'];elapsed=z['elapsed']
    assert c.shape==(160,6,32,4,8) and np.isfinite(c).all() and (np.diff(elapsed)>0).all()
    L=max(70,min(330,2*int(90*1950/(79*elapsed[1])/2)))
    assert list(dur)==[90,90]+[L]*158
    assert np.array_equal(c[...,6],np.broadcast_to((np.minimum(300,dur)-60)[:,None,None,None]*np.array([400,400,0,400]),c.shape[:-1]))
    assert not c[...,7].any()
    log=pd.read_csv(R/'evolution.csv',float_precision='round_trip')
    assert len(log)==960
    for gen in range(160):
        for j in range(6):
            r=log.iloc[gen*6+j];x=c[gen,j]
            assert (r.generation,r.arm,r.rep,r.seconds,r.elapsed_s)==(gen+1,A[j//2],j%2,dur[gen],elapsed[gen])
            y=train.score(x,j//2).mean(1)
            np.testing.assert_allclose(r.iloc[5:].to_numpy(float),[y.mean(),y.max(),*x.mean((0,1))[:6],x[:,:,6].sum(),0],rtol=1e-13,atol=1e-14)
    g,m=train.candidates(c)
    s=np.load('raw/selection.npz')
    assert np.array_equal(g,s['genes']) and np.array_equal(m,s['centers'])
    cc,y=train.selection(lib,g)
    assert np.array_equal(cc,s['metrics']) and np.array_equal(y,s['scores'])
    final=pd.read_csv(R/'selection.csv',float_precision='round_trip')
    assert len(final)==24
    for a in range(3):
        u,v,r,b,k,e,_,_=np.moveaxis(cc[a],-1,0)
        independent=2*u+2*v+[4*r,k,2*r+.45*b+k+.3*e][a]
        np.testing.assert_allclose(independent.mean((1,2)),y[a],rtol=1e-14)
        assert np.array_equal(g[8*a+y[a].argmax()],blind.genes()[a])
        for i in range(8):
            row=final.iloc[8*a+i]
            assert (row.arm,row.candidate,row.rep,row.fitness,row.selected)==(A[a],i,i//4,y[a,i],int(i==y[a].argmax()))
            assert row.origin==['mean120','mean140','mean160','best_draw'][i%4]
            np.testing.assert_allclose(row.iloc[6:].to_numpy(float),[*cc[a,i].mean((0,1))[:6],cc[a,i,:,:,6].sum(),0],rtol=1e-13)
    return dict(training_checks=int(c[...,6].sum()),selection_checks=int(cc[...,6].sum()),
        selection_replay_lives=768,evolution_history_rows=len(log),champion_indices=y.argmax(1).tolist(),
        training_seconds=float(elapsed[-1]),training_horizon=L)

def independent_p(d):
    # Direct integer generating polynomial with radix 2**40. Each coefficient
    # counts subsets. At n<=32 there is no carry from adjacent coefficients.
    from scipy.stats import rankdata
    d=d[d!=0]
    ranks=np.rint(2*rankdata(abs(d))).astype(int)
    poly=1
    for rank in ranks:poly+=poly<<(40*int(rank))
    limit=min(sum(ranks[d>0]),sum(ranks[d<0]))
    tail=sum((poly>>(40*k))&((1<<40)-1) for k in range(int(limit)+1))
    return min(1,2*tail/2**len(d))
def audit_stats():
    c,o,w=stats.frames()
    data=stats.matrix(c,o,w)
    t=stats.paired(data)
    saved=pd.read_csv(R/'paired_holm.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(saved,t,check_exact=True)
    assert len(t)==1104
    for row in t.itertuples():
        x=data[row.metric]
        val=x.mean(axis=1) if row.field=='All' else x[:,F.index(row.field)]
        diff=val[A.index(row.arm_a)]-val[A.index(row.arm_b)]
        assert independent_p(diff)==row.p_exact
    high=0
    for i,r in enumerate(t.sort_values('p_exact').itertuples()):
        high=max(high,r.p_exact*(len(t)-i))
        assert min(1,high)==r.p_holm
    assert json.loads((R/'summary.json').read_text())==stats.summarize(c,o,w,t)
    return len(t)
def audit(tag):
    blind.guard();check('inputs')
    g=blind.genes()
    math=blind.tests(tag+'tests',g)
    tr=audit_train(train.start(tag+'train'))
    print('PASS math, training ledger, 768 selection replays',flush=True)
    x,h,t=blind.native(tag+'exam',g)
    orig=json.loads(Path('raw/measured.json').read_text())
    assert orig['native_sha256']==hashlib.sha256(x).hexdigest()
    assert math==orig['math']
    err=blind.atlas_check(x)
    assert err==orig['atlas_errors']
    z=np.load('raw/curves.npz')
    assert np.array_equal(z['digest'],h) and np.array_equal(z['curves'],blind.trajectory(x))
    assert z['timing'].shape==(2,4,5,32,3) and (z['timing']>0).all() and z['timing'].max()<.2
    assert np.array_equal(z['detail'],blind.detail(x))
    for name,df in blind.tables(x,h).items():
        pd.testing.assert_frame_equal(pd.read_csv(R/(name+'.csv'),float_precision='round_trip'),df,check_exact=True)
    comparisons=audit_stats()
    tt=z['timing']
    return dict(engineering_pass=True,mujoco='4.2.0',precision='mjtNum FP64, C2 FP32 sensor/action boundary',openmp_threads=32,
        genes_bytes_per_arm=int(g[0].nbytes),channels_permutation_cases=48,posture_axes=4,odd_cases=100000,**math,**tr,
        atlas_max_errors_rho_V_K_d=err,blind_main_lives=1280,blind_clones=1280,blind_replay_lives=1280,
        blind_torque_checks=int(x[...,18].sum()),max_disconnected_torque=float(x[...,19].max()),
        slowest_instance_p99_ms=float(tt[...,0].max()),slowest_live_p99_ms=float(tt[...,1].max()),
        slowest_clone_p99_ms=float(tt[...,2].max()),replay_max_p99_ms=float(t.max()),
        comparisons_verified=comparisons,blind_rows_sha256=orig['native_sha256'],
        no_plastic_prefix_equal=True,pure_read_zero_variance=True,hash_verified=True)
if __name__=='__main__':
    data=audit('audit')
    save(R/'audit.json',data)
    print(data)

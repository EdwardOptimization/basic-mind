from run_confirm import stages, check_lock
from stats import *
import json
from pathlib import Path

def tables():
    data, probes = [], []
    for s in seeds:
        for k,a in enumerate(arms,1):
            with np.load(f'raw/{s}_{k}.npz') as z:
                L = z['log']
                speed, match = z['probe']
                # End-of-tick quaternion. The logged upright flag uses MuJoCo xmat.
                xy = z['sub'][3000:15000,-1,4:6]
            row = dict(seed=s,arm=a)
            for stage,(i,j) in stages.items():
                v,c,u,on,t,pen,dw,*_ = L[i*50:j*50].T
                row.update({stage+'_v':v.mean()*1000,stage+'_c':int(c.sum()),
                            stage+'_up':u.mean(),stage+'_awake':int(on.sum()),
                            stage+'_updates':int((dw!=0).sum())})
            row.update(flip=bool((1-2*(xy**2).sum(axis=1)<=0).any()),
                       snap_ms=20*max(np.flatnonzero(L[15000:,3])+1,default=0),
                       p99_ms=np.percentile(L[:,4],99)/1e6,pen_mm=L[:,5].max()*1000)
            data.append(row)
            probes.append(dict(seed=s,arm=a,healthy_v=row['healthy_v'],probe_v=speed*1000,exact=bool(match)))
    df = pd.DataFrame(data)
    probes = pd.DataFrame(probes)
    up = df.query('arm=="StreamLowD" and late_up==1').seed
    df['stream_late_upright'] = df.seed.isin(up)
    summary = []
    for label,group in [('all',df),('upright',df[df.stream_late_upright]),('other',df[~df.stream_late_upright])]:
        for a,g in group.groupby('arm',sort=False):
            summary.append(dict(subset=label,arm=a,n=len(g),**g.filter(regex='_(v|c|up)$').mean().to_dict(),
                                climb=(g.late_v-g.early_v).mean(),flips=int(g.flip.sum()),
                                false_wakes=int((g.noise_awake>0).sum()),snap_max_ms=int(g.snap_ms.max()),
                                matches=int(probes.loc[g.index,'exact'].sum())))
    return dict(per_seed=df,matched_probe=probes,summary=pd.DataFrame(summary),contrasts=contrasts(df))

def outcomes(t):
    d=t['per_seed']
    a=t['summary'].iloc[:4]
    w=t['contrasts'].win.to_numpy()
    return dict(C0=bool((a.healthy_v>=450).all() and (d.healthy_up==1).all() and
                         not d.healthy_awake.any() and not d.healthy_updates.any() and
                         d.p99_ms.max()<1 and d.pen_mm.max()<26),
                C1=bool(w[[0,1,2,3,6]].all()),C2=bool(w[4:6].all()),
                C3=bool(a.false_wakes.iloc[0]<=1 and a.snap_max_ms.iloc[0]<200 and a.matches.iloc[0]==16))

if __name__=='__main__':
    check_lock()
    t=tables()
    for name,frame in t.items():
        frame.to_csv('results/'+name+'.csv',index=False)
    print(t['summary'][['subset','arm','n','healthy_v','early_v','late_v','late_c','climb','flips','false_wakes','snap_max_ms','matches']].to_string(index=False))
    print(t['contrasts'].to_string(index=False))
    d=t['per_seed']
    print(d.iloc[::4][['seed','late_v','late_up','flip']])
    print(outcomes(t),d.pen_mm.max(),d.p99_ms.max())

def resources():
    from common import actor,pred,basis_load
    result={'units':'ms, bytes','timer':'net, gate, action, prediction only',
            'memory_scope':'Array payloads only, not peak RSS. Excludes scratch, gate, logging and unused DNA state.',
            'shared_actor_predictor_bytes':sum(x.nbytes for x in actor+pred),
            'shared_mu_proj_bytes':sum(basis_load()[key].nbytes for key in ['mu','proj'])}
    for k,a in enumerate(arms,1):
        times=[]
        for seed in seeds:
            with np.load(f'raw/{seed}_{k}.npz') as f:
                times.append(f['log'][:,4]/1e6)
        result[a]=dict(p50_ms=np.median(times),pooled_p99_ms=np.percentile(times,99),
                       worst_run_p99_ms=np.percentile(times,99,axis=1).max(),
                       allocated_w_e_xi_bytes=3*8*(1032 if k==2 else 40),
                       trainable_parameters=[40,1032,0,0][k-1])
    return result

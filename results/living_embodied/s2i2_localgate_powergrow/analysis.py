"""Summaries in seed x arena pairs. Only the 130 pre-registered tests have p-values."""
import runtime
import json,csv,io
import numpy as np
from pathlib import Path
from pipeline import arms,fields,dump,check,scales,caps
from dynamics import spectrum,describe

metrics='imit_cos imit_rel_err imit_rel_pass imit_yaw_cos early_K_rel Crawler6_imit_cos Hex12_imit_cos Hex12_imit_rel_pass waypoint_pass sum_p2'.split()
contrasts=['LocalGate main effect','PowerGrow main effect','Interaction','B - A','D - C','D - A','B - B_NoPlastic','D - D_NoPlastic','D - D_WrongDemo','D_M32 - D_M8','D_M32 - D','C_M32 - C_M8','(D_M32 - D_M8) - (C_M32 - C_M8)']
units={'imit_pass':40,'imit_rel_pass':40,'waypoint_pass':5,'Hex12_imit_rel_pass':8}
skills=['Weave','Fig8','Switch','Orbit']
bodies={'Quad8':slice(0,3),'Crawler6':slice(3,4),'Hex12':slice(4,5)}
periods=[('life',0,330),('birth',0,20),('storm',20,40),('pre',50,60),('wake',60,70),('adapt',70,300),('repair',300,330)]

def differences(x,m):
    den=units.get(m,1)
    if m in units:x=np.rint(x*den).astype('i')
    a,b,c,d,c8,c32,d8,d32,ap,bp,dp,dw,dg=x
    return np.array([((b+d)-(a+c))/2,((c+d)-(a+b))/2,((d-c)-(b-a))/2,b-a,d-c,d-a,b-bp,d-dp,d-dw,d32-d8,d32-d,c32-c8,(d32-d8)-(c32-c8)])/den

def exact(d):
    d = d[d != 0]
    x = np.abs(d)
    ranks = 1 + (x[:, None] < x).sum(0) + (x[:, None] <= x).sum(0)
    # rank doubled = 1 + #strictly smaller + #no larger
    w = int(ranks[d > 0].sum())
    v = int(ranks.sum()) - w
    freq = np.array([1], dtype=np.int64)
    for r in ranks:
        freq = np.pad(freq, (0, r)) + np.pad(freq, (r, 0))
    return (
        len(d),
        w / 2,
        v / 2,
        min(1.0, float(2 * freq[: min(v, w) + 1].sum() / 2 ** len(d))),
    )


def holm(seed):
    rows = []
    for m in metrics:
        for k, d in zip(contrasts, differences(seed[m], m)):
            n, w, v, p = exact(d)
            rows.append(
                dict(
                    metric=m,
                    contrast=k,
                    n=32,
                    nonzero=n,
                    mean_delta=d.mean(),
                    median_delta=np.median(d),
                    Wplus=w,
                    Wminus=v,
                    p_exact=p,
                )
            )
    adj = 0.0
    for i, r in enumerate(sorted(rows, key=lambda r: r["p_exact"])):
        adj = min(1.0, max(adj, (len(rows) - i) * r["p_exact"]))
        r.update(p_holm=adj, reject=int(adj <= 0.05))
    return rows


def write(name,rows,verify=False):
    b=io.StringIO()
    w=csv.DictWriter(b,rows[0].keys())
    w.writeheader();w.writerows(rows)
    path=Path('results',name+'.csv')
    if not verify:path.write_bytes(b.getvalue().encode())
    assert b.getvalue().encode()==path.read_bytes(),name

def teacher_seconds(x):
    z=x.reshape(-1,50,3).astype('d')/[.2,.2,.8]
    z=np.cumsum(z,axis=1)[:,-1]/50
    z*=np.minimum(1,3/np.maximum(np.linalg.norm(z,axis=-1),1e-30))[:,None]
    return z

def corr(x,y):
    a=x-x.mean(-2,keepdims=True)
    b=y-y.mean(-2,keepdims=True)
    den=np.sqrt((a*a).sum(-2)*(b*b).sum(-2))
    return np.divide((a*b).sum(-2),den,out=np.zeros_like(den),where=den!=0)

def orders():
    order=(np.arange(32)[:,None]+np.arange(8))%8
    for sl in [slice(4),slice(4,8)]:
        assert (np.bincount(order[:,sl].ravel())==16).all()
    return order

def rms_scale(x):
    return np.sqrt((x*x).sum(-1).mean(-1,keepdims=True))[...,None]+.15

def probe_data(P,lib):
    x=P[...,98:].reshape(13,32,5,80,4)
    targets=np.stack([teacher_seconds(lib*s).reshape(8,10,3)[orders()] for s in scales])
    y=targets.reshape(13,32,1,80,3)
    return x[...,:3],x[...,3].astype(bool),y

def probe_consequences(x,up,y):
    # Preserve chronological order, including through the repair boundary.
    V=np.zeros_like(x[...,0])
    for ix in np.ndindex(x.shape[:-2]):
        C=np.zeros((24,3))
        m=1
        v=0.
        for t,z in enumerate(x[ix]):
            if up[ix][t] and m<24 and ((z-C[:m])**2).sum(1).min()>.1225:
                C[m]=z
                m+=1
                q=C[:m]-C[:m].mean(0)
                v=.5*np.log2(np.linalg.det(np.eye(3)+q.T@q/(.1225*m)))
            V[ix][t]=v
    def ema(s):
        a=(s*s).sum(-1)
        for t in range(1,80):
            a[...,t]=a[...,t-1]+.05*(a[...,t]-a[...,t-1])
        return s/(np.sqrt(a)[...,None]+.15)
    def kval(diff,temp):
        r=up*np.exp(-(diff*diff).sum(-1)/temp)
        for t in range(80):
            r[...,t]=.1*r[...,t]+(.9*r[...,t-1] if t else 0.)
        return r*V
    return V,kval(x-y,.245),kval(ema(x)-ema(y),.35)

def track(P,lib):
    x,up,y=probe_data(P,lib)
    norm=lambda a:np.linalg.norm(a,axis=-1)
    rel=norm(x/rms_scale(x)-y/rms_scale(y))
    active=norm(y)>.15
    den=norm(x)*norm(y)
    co=np.divide((x*y).sum(-1),den,out=np.zeros_like(den),where=den!=0)
    def clips(t):return t.reshape(*t.shape[:-1],8,10)
    cnt=clips(active).sum(-1)
    assert (cnt>0).all()
    cos=clips(co*active).sum(-1)/cnt
    err=clips(norm(x-y)).mean(-1)
    re=clips(rel).mean(-1)
    ok=clips(up).all(-1)&(cos>=.5)
    V,ka,kr=probe_consequences(x,up,y)
    def select(a,keep):
        return np.stack([a[:,j][:,:,keep[j]] for j in range(32)],axis=1)
    def aggregate(keep):
        sec=keep.repeat(10,axis=1)
        def avg(t):return select(t,keep).mean(-1)
        c=corr(select(x,sec),select(y,sec))
        yaw=keep&((orders()//2%2)==1)
        yc=None
        if yaw.any():
            ys=yaw.repeat(10,axis=1)
            yc=corr(select(x,ys),select(y,ys))[...,2]
        full=keep.all()
        def kmean(t):return t[...,40:].mean(-1) if full else select(t,sec).mean(-1)
        result=dict(imit_cos=avg(cos),imit_corr=c.mean(-1),imit_err=avg(err),
            imit_rel_err=avg(re),imit_pass=avg(ok&(err<=.85)),imit_rel_pass=avg(ok&(re<=.75)),
            imit_V=select(V,sec)[...,-1],imit_K_abs=kmean(ka),imit_K_rel=kmean(kr),
            imit_up=select(up,sec).mean(-1),imit_vx_corr=c[...,0],imit_vy_corr=c[...,1],imit_wz_corr=c[...,2])
        if yc is not None:result['imit_yaw_cos']=yc
        return result
    total=aggregate(np.ones((32,8),bool))
    skill=[aggregate(orders()//2==k) for k in range(4)]
    half=[aggregate(np.broadcast_to(np.arange(8)//4==k,(32,8))) for k in range(2)]
    # Skill x phase cells have uneven per-seed counts. Pool clips descriptively.
    cross=[]
    for i,a in enumerate(arms):
        for body,sl in dict(All=slice(None),**bodies).items():
            for k,name in enumerate(skills):
                for h,phase in enumerate(['injured','repaired']):
                    keep=(orders()//2==k)&(np.arange(8)//4==h)
                    assert keep.sum()==32
                    def pick(t):return t[i,:,sl,:].transpose(0,2,1)[keep]
                    cross.append(dict(group=a,morphology=body,skill=name,phase=phase,clips=pick(cos).size,
                        imit_cos=pick(cos).mean(),imit_err=pick(err).mean(),imit_rel_err=pick(re).mean(),
                        imit_pass=pick(ok&(err<=.85)).mean(),imit_rel_pass=pick(ok&(re<=.75)).mean()))
    return total,skill,half,cross

def derive(rec,P,lib):
    imitation,per_skill,half,cross=track(P,lib)
    R=P[...,:42].reshape(13,32,5,6,7)
    S=P[...,49:70].reshape(13,32,5,3,7)
    def mean(k,l=0,h=330):return rec[...,l:h,k].mean(-1)
    active=rec[...,53]
    assert (active>=1).all() and (active<=np.array(caps)[:,None,None,None]).all()
    assert (np.diff(active,axis=-1)>=0).all()
    assert np.array_equal(np.broadcast_to(np.array(caps)[:,None,None],P[...,71].shape),P[...,71])
    assert np.array_equal(P[...,72:80],active[...,np.array([1,20,40,60,70,270,300,330])-1])
    assert np.max(abs(rec[...,54]-rec[...,22]*(2*np.array(caps)[:,None,None,None]+9)))<1e-12
    vals=dict(early_K_rel=(rec[...,60:160,4]*rec[...,60:160,5]).mean(-1),
              active_cols_60=active[...,59],active_cols_270=active[...,269],active_cols_330=active[...,329],
              frac_over_16=(active[...,329]>16).astype(float),remodel_total=mean(54),
              **imitation,hit6=R[...,6].mean(-1),cos6=R[...,3].mean(-1),spin_cos=R[...,4:,3].mean(-1),
              hold_err=P[...,70],switch_hit=S[...,0,6]*S[...,2,6],waypoint_pass=P[...,45],
              waypoint_mm_s=P[...,42],waypoint_injured=P[...,95],waypoint_repaired=P[...,96],
              upright=mean(3),rho_imit=mean(4),V_imit=rec[...,-1,5],K_imit=(rec[...,165:,4]*rec[...,165:,5]).mean(-1),
              ATP_total=mean(19),ATP_active=mean(19)-.70,col=mean(21),remodel=mean(22),dither=mean(24),
              sum_p2=mean(8),sigma2=mean(7),pre=mean(7,50,60),wake=mean(7,60,70))
    assert np.max(abs(vals['ATP_active']-vals['col']-40*vals['remodel']-12*vals['dither']))<1e-12
    seed={k:v.mean(-1) for k,v in vals.items()}
    seed.update(Crawler6_imit_cos=vals['imit_cos'][...,3],Hex12_imit_rel_pass=vals['imit_rel_pass'][...,4],wake_ratio=seed['wake']/seed['pre'],Hex12_imit_cos=vals['imit_cos'][...,4],Hex12_waypoint_pass=vals['waypoint_pass'][...,4])
    assert all(np.isfinite(v).all() for v in seed.values())
    return vals,seed,per_skill,half,cross

def rows_for(seed):
    return [dict(group=a,seed=8101+j,**{k:v[i,j] for k,v in seed.items()}) for i,a in enumerate(arms) for j in range(32)]

def xray(rec):
    for i,a in enumerate(arms):
        for body,sl in dict(All=slice(None),**bodies).items():
            for phase,l,h in periods:
                r=rec[i,:,sl,l:h]
                def m(k):return r[...,k].mean()
                yield dict(group=a,morphology=body,phase=phase,start=l,end=h,ATP_total=m(19),ATP_active=m(19)-.7,
                           col=m(21),remodel_total=m(54),remodel40=40*m(22),dither12=12*m(24),sum_p2=m(8),sigma2=m(7),action2=m(52),
                           upright=m(3),rho_imit=m(4),V_imit=m(5),K_phase=(r[...,4]*r[...,5]).mean())
def tables(rec,P,lib,verify=False):
    vals,seed,ps,half,cross=derive(rec,P,lib)
    write('paired_seeds',rows_for(seed),verify)
    write('paired_holm',holm(seed),verify)
    write('atp_xray',list(xray(rec)),verify)
    summary={a:{k:v[i].mean() for k,v in seed.items()} for i,a in enumerate(arms)}
    morph=[];skill=[];phases=[];scale_rows=[]
    for i,a in enumerate(arms):
        for body,sl in dict(All=slice(None),**bodies).items():
            def means(m):return {k:v[i,:,sl].mean() for k,v in m.items()}
            row=dict(group=a,morphology=body,**means(vals))
            row['wake_ratio']=row['wake']/row['pre']
            if body!='All':morph.append(row)
            for name,m in zip(skills,ps):
                skill.append(dict(group=a,morphology=body,skill=name,imit_yaw_cos='',**{k:v for k,v in means(m).items() if k!='imit_yaw_cos'}))
                if 'imit_yaw_cos' in m:skill[-1]['imit_yaw_cos']=m['imit_yaw_cos'][i,:,sl].mean()
            for name,m in zip(['injured','repaired'],half):
                phases.append(dict(group=a,morphology=body,phase=name,**means(m)))
            if i in [2,3,4,5,6,7]:
                scale_rows.append(dict(arm=a[0],cap=caps[i],**row))
    write('scaling_curve',sorted(scale_rows,key=lambda r:(r['arm'],r['cap'],r['morphology'])),verify)
    column=[]
    for i,a in enumerate(arms):
        z=rec[i]
        for t in range(331):
            x=z[...,t-1,53] if t else np.full((32,5),8 if i in (0,1,8,9) else 0)
            column.append(dict(group=a,cap=caps[i],second=t,active=x.mean(),min_active=x.min(),max_active=x.max(),
                          frac_over_16=(x>16).mean(),frac_full=(x==caps[i]).mean(),
                          sum_p2=z[...,t-1,8].mean() if t else '',remodel_total=z[...,t-1,54].mean() if t else ''))
    write('column_xray',column,verify)
    write('imitation_by_phase',phases,verify)
    write('skill_phase',cross,verify)
    write('imitation_by_morphology',morph,verify)
    write('imitation_by_skill',skill,verify)
    if not verify:dump('results/summary.json',summary)
    assert json.loads(Path('results/summary.json').read_text())==summary
    return seed

def read(name):return json.loads(Path('raw/'+name+'.json').read_text())
def audit():
    g=read('timing')['gens']
    gate={}
    for k in ['pre','champion']:
        d=read(k)
        v=list(d['arms'].values())
        cases=[y for x in v for y in x['parity'].values()]
        gate[k]=dict(passed=d['passed'],max_action=max(r['action'] for r in cases),max_ATP=max(r['ATP_total'] for r in cases),
                    min_ATP=min(min(r['min_cpu'],r['min_gpu']) for r in cases),
                    max_perm=max(max(x['perm_error'],x['imu_error']) for x in v),reference_max=v[0]['reference_max'],max_active_diff=max(r['active_diff'] for r in cases),silent_drift=max(x.get('silent_drift',0) for x in v),teacher_only_error=max(z['after_first'] for x in v for z in x['scaling'] if z['group'].startswith('teacher_')),
                    v_injection=max(max(x['v_injection'],x['gpu_v_injection']) for x in v),
                    **{u:max(z[u] for x in v for z in x['scaling'] if not z['group'].startswith('teacher_')) for u in ('tick0','full','after_first')})
    native={}
    for k in ['selection','blind']:
        d=read(k)
        native[k]=dict(n=d['n'],checks=d['checks'],max_torque=0,seconds=d['seconds'],
                       p99_max_ms={a:np.max(b) for a,b in d['p99_ms'].items()},traces=d['trajectories'])
    return dict(gates=gate,native=native,clones=8320,groups=arms,fields=fields,device=read('timing')['device'],
                training_lives=len(g)*16384,seconds=read('timing')['evolution_s'],
                torque_checks=[r['torque_checks'] for r in g if r['torque_checks']],sentinel_max_torque=0,
                overflow_flags={b:sum(r[b][6] for r in g) for b in ['quad','crawler']},
                raw_bytes=sum(x.stat().st_size for x in Path('raw').iterdir()),tests=130,alpha=.05)
if __name__=='__main__':
    check('initial','sources','training','demos','native','frozen','champion','stage2')
    rec=np.load('tmp/records.npy',mmap_mode='r')
    P=np.load('raw/blind.npz')['probe']
    lib=np.load('raw/demos_test.npz')['s_other']
    tables(rec,P,lib)
    dump('results/micro_rnn_spectrum.json',spectrum())
    dump('results/audit.json',audit())
    assert audit()['raw_bytes']<35000000

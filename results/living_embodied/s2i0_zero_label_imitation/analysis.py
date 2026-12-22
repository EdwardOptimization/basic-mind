"""Summaries in seed x arena pairs. Only the 100 pre-registered tests have p-values."""
import runtime
import json,csv,io
import numpy as np
from pathlib import Path
from pipeline import arms,fields,dump,check,reference_gene
from dynamics import spectrum,describe

metrics='imit_cos imit_err imit_pass imit_yaw_cos imit_K Hex12_imit_cos waypoint_pass Hex12_waypoint_pass spin_cos ATP_active'.split()
contrasts=['ImitDemo main effect','BasalATP main effect','Interaction','C - A','D - B','D - C','C - R8C_ZeroShot','C - C_NoPlastic','D - D_NoPlastic','C - C_WrongDemo']
units={'imit_pass':40,'waypoint_pass':5,'Hex12_waypoint_pass':1}
skills=['Weave','Fig8','Switch','Orbit']
bodies={'Quad8':slice(0,3),'Crawler6':slice(3,4),'Hex12':slice(4,5)}
periods=[('life',0,330),('birth',0,20),('storm',20,40),('pre',50,60),('wake',60,70),('adapt',70,300),('repair',300,330)]

def differences(x,m):
    den=units.get(m,1)
    if m in units:x=np.rint(x*den).astype('i')
    a,b,c,d,r,cp,dp,w=x
    return np.array([((c+d)-(a+b))/2,((b+d)-(a+c))/2,((d-c)-(b-a))/2,c-a,d-b,d-c,c-r,c-cp,d-dp,c-w])/den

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

def track(x,up,y,overall):
    # (..., seconds, axes), compute centered atlas of upright student seconds only.
    dist=np.linalg.norm(x-y,axis=-1)
    yt=np.linalg.norm(y,axis=-1)
    den=np.linalg.norm(x,axis=-1)*yt
    co=np.divide((x*y).sum(-1),den,out=np.zeros_like(den),where=den!=0)
    def clips(t):return t.reshape(*t.shape[:-1],-1,10)
    cos=clips(co*(yt>.15)).sum(-1)/clips(yt>.15).sum(-1)
    err=clips(dist).mean(-1)
    ok=clips(up).all(-1)&(cos>=.50)&(err<=.85)
    cor=corr(x,y)
    yaw_idx=np.r_[20:40,60:80] if overall else np.arange(len(y))
    yaw=corr(x[...,yaw_idx,2:],y[yaw_idx,2:])[...,0]
    sq=dist**2
    rho=np.zeros_like(sq[...,0])
    for j in range(len(y)):
        rho=.9*rho+.1*up[...,j]*np.exp(-sq[...,j]/.245)
    V=np.empty_like(rho)
    for ix in np.ndindex(V.shape):
        C=np.zeros((24,3));m=1
        for z in x[ix][up[ix].astype(bool)]:
            if ((z-C[:m])**2).sum(1).min()>.1225:
                C[m]=z;m+=1
                if m==24:break
        q=C[:m]-C[:m].mean(0)
        V[ix]=.5*np.log2(np.linalg.det(np.eye(3)+q.T@q/(.1225*m)))
    return dict(imit_cos=cos.mean(-1),imit_corr=cor.mean(-1),imit_err=err.mean(-1),
                imit_yaw_cos=yaw,imit_V=V,imit_K=rho*V,imit_pass=ok.mean(-1),
                imit_rho=rho,imit_up=up.mean(-1),imit_vx_corr=cor[...,0],imit_vy_corr=cor[...,1],imit_wz_corr=cor[...,2])

def derive(rec,P,lib):
    y=teacher_seconds(lib)
    data=P[...,98:].reshape(8,32,5,80,4)
    def probe(sl,overall=False):
        return track(data[...,sl,:3],data[...,sl,3],y[sl],overall)
    imitation=probe(slice(None),True)
    per_skill=[probe(slice(i*20,i*20+20)) for i in range(4)]
    R=P[...,:42].reshape(8,32,5,6,7)
    S=P[...,49:70].reshape(8,32,5,3,7)
    def mean(k,l=0,h=330):return rec[...,l:h,k].mean(-1)
    vals=dict(**imitation,hit6=R[...,6].mean(-1),cos6=R[...,3].mean(-1),spin_cos=R[...,4:,3].mean(-1),
              hold_err=P[...,70],switch_hit=S[...,0,6]*S[...,2,6],waypoint_pass=P[...,45],
              waypoint_mm_s=P[...,42],waypoint_injured=P[...,95],waypoint_repaired=P[...,96],
              upright=mean(3),rho_imit=mean(4),V_imit=rec[...,-1,5],K_imit=(rec[...,165:,4]*rec[...,165:,5]).mean(-1),
              ATP_total=mean(19),ATP_active=mean(19)-.70,col=mean(21),remodel=mean(22),dither=mean(24),
              sum_p2=mean(8),sigma2=mean(7),pre=mean(7,50,60),wake=mean(7,60,70))
    assert np.max(abs(vals['ATP_active']-vals['col']-40*vals['remodel']-12*vals['dither']))<1e-12
    seed={k:v.mean(-1) for k,v in vals.items()}
    seed.update(wake_ratio=seed['wake']/seed['pre'],Hex12_imit_cos=vals['imit_cos'][...,4],Hex12_waypoint_pass=vals['waypoint_pass'][...,4])
    assert all(np.isfinite(v).all() for v in seed.values())
    return vals,seed,per_skill

def rows_for(seed):
    return [dict(group=a,seed=8101+j,**{k:v[i,j] for k,v in seed.items()}) for i,a in enumerate(arms) for j in range(32)]

def xray(rec):
    for i,a in enumerate(arms):
        for body,sl in dict(All=slice(None),**bodies).items():
            for phase,l,h in periods:
                r=rec[i,:,sl,l:h]
                def m(k):return r[...,k].mean()
                yield dict(group=a,morphology=body,phase=phase,start=l,end=h,ATP_total=m(19),ATP_active=m(19)-.7,
                           col=m(21),remodel40=40*m(22),dither12=12*m(24),sum_p2=m(8),sigma2=m(7),action2=m(52),
                           upright=m(3),rho_imit=m(4),V_imit=m(5),K_phase=(r[...,4]*r[...,5]).mean())
def tables(rec,P,lib,verify=False):
    vals,seed,ps=derive(rec,P,lib)
    write('paired_seeds',rows_for(seed),verify)
    write('paired_holm',holm(seed),verify)
    write('atp_xray',list(xray(rec)),verify)
    summary={a:{k:v[i].mean() for k,v in seed.items()} for i,a in enumerate(arms)}
    morph=[];skill=[]
    for i,a in enumerate(arms):
        for body,sl in dict(All=slice(None),**bodies).items():
            if body!='All':
                row=dict(group=a,morphology=body,**{k:v[i,:,sl].mean() for k,v in vals.items()})
                row['wake_ratio']=row['wake']/row['pre']
                morph.append(row)
            for name,m in zip(skills,ps):
                skill.append(dict(group=a,morphology=body,skill=name,**{k:v[i,:,sl].mean() for k,v in m.items()}))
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
                    max_perm=max(max(x['perm_error'],x['imu_error']) for x in v),reference_max=max(x['reference_max'] for x in v),
                    v_injection=max(max(x['v_injection'],x['gpu_v_injection']) for x in v),
                    **{u:max(z[u] for x in v for z in x['scaling']) for u in ('tick0','full','after_first')})
    native={}
    for k in ['selection','blind']:
        d=read(k)
        native[k]=dict(n=d['n'],checks=d['checks'],max_torque=0,seconds=d['seconds'],
                       p99_max_ms={a:np.max(b) for a,b in d['p99_ms'].items()},traces=d['trajectories'])
    return dict(gates=gate,native=native,clones=5120,groups=arms,fields=fields,device=read('timing')['device'],
                training_lives=len(g)*16384,seconds=read('timing')['evolution_s'],
                torque_checks=[r['torque_checks'] for r in g if r['torque_checks']],sentinel_max_torque=0,
                overflow_flags={b:sum(r[b][6] for r in g) for b in ['quad','crawler']},
                raw_bytes=sum(x.stat().st_size for x in Path('raw').iterdir()),tests=100,alpha=.05)
if __name__=='__main__':
    check('initial','sources','training','demos','native','frozen','champion','stage2')
    rec=np.load('tmp/records.npy',mmap_mode='r')
    P=np.load('raw/blind.npz')['probe']
    lib=np.load('raw/demos_test.npz')['s_other']
    cols=[3,4,5,7,8,19,21,22,24]
    np.savez_compressed('raw/online.npz',columns='up rho V sigma2 sum_p2 ATP_total col remodel dither'.split(),seconds=rec[...,cols].astype('f'))
    tables(rec,P,lib)
    dump('results/micro_rnn_spectrum.json',{**spectrum(),'R8C-ZeroShot':describe(reference_gene())})
    dump('results/audit.json',audit())
    assert audit()['raw_bytes']<30000000

from pipeline import *
from streams import balance
import io
def write(name,rows,verify=False):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
    dest=Path('results/'+name+'.csv')
    if verify:assert dest.read_bytes()==buf.getvalue().encode(),name
    else:dest.write_bytes(buf.getvalue().encode())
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


axes=['X','Y','Z','Diagonal']
scopes=['All','Hand16','Hand20','Hand24','TrainAxes']+axes+['Hand'+str(n)+k for n in hands for k in axes]+['Axis'+str(i) for i in range(14)]
fields=['U','K_first','K_fast','cos_read','K_read_signed','pass_read','active','gain','U_read','n_pass','K3','cut_early_gap','cut_late_gap','recovery','repair_gap','K_cut','K_repaired']
tests=['All','Hand24','Diagonal','Hand24Diagonal','X','Y','Z','Hand24X','Hand24Y','Hand24Z']
def stat_table(summary):
    rows=[]
    for scope in tests:
        def test(metric,contrast,d):
            assert np.isfinite(d).all()
            nz,w,v,p=exact(d)
            rows.append(dict(scope=scope,metric=metric,contrast=contrast,n=32,nonzero=nz,mean_delta=d.mean(),
                             median_delta=np.median(d),Wplus=w,Wminus=v,p_exact=p))
        S=summary[scope]
        for metric in ['cos_read','K_read_signed','pass_read']+(['K3','U','K_first','K_fast','gain','cut_early_gap','cut_late_gap','recovery','repair_gap'] if scope in ('All','Hand24') else []):
            injury=metric in fields[11:]
            x=S[metric]
            if metric=='pass_read':
                count=(1 if 'Hand24' in scope else 3)*(8 if 'Diagonal' in scope else 2 if scope[-1] in 'XYZ' else 14)
                x=S['n_pass'].astype(int)
            else:count=1
            a,b,c,d=x[:4]
            for k,q in [('TactileLoad',((b+d)-(a+c))/2),('TrunkRes',((c+d)-(a+b))/2),('Interaction',(d-c)-(b-a)),('B-A',b-a),('D-C',d-c),('D-A',d-a)]:
                test(metric,k,q/count)
            for i in range(4):
                if injury or metric in ['gain','K_read_signed','K_fast','cos_read']:test(metric,arms[i]+' vs 0',x[i])
                if injury:continue
                for j in range(18+i,34,4):test(metric,arms[j]+' minus '+arms[i],(x[j]-x[i])/count)
                order=sorted([j for j in range(18) if arms[j][0]==arms[i]],key=lambda j:caps[j])
                for j,k in list(zip(order,order[1:]))+[(order[0],order[-1]),(order[0],i)]:
                    test(metric,arms[i]+f' M{caps[k]}-M{caps[j]}',(x[k]-x[j])/count)
                if scope=='Hand24':
                    def gap(f):
                        return S[f][i]-(summary['Hand16'][f][i]+summary['Hand20'][f][i])/2
                    v=gap(metric) if metric!='pass_read' else gap('n_pass')/14
                    test(metric,arms[i]+' H24 minus train',v)
    p=np.array([r['p_exact'] for r in rows]);idx=np.argsort(p)
    val=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    for i,h in zip(idx,val):rows[i].update(p_holm=h,reject=int(h<=.05))
    return rows

def summaries(raw):
    summary={}
    for scope in scopes:
        groups=[]
        for i in range(len(arms)):
            ns=hands if not scope.startswith('Hand') else [int(scope[4:6])]
            a=np.stack([raw[i,n] for n in ns])
            def mask(ids):
                if scope.startswith('Axis'):return ids==int(scope[4:])
                if 'Diagonal' in scope:return ids>=6
                if scope=='TrainAxes':return ids<6
                if scope[-1] in 'XYZ':return (ids<6)&(ids%3=='XYZ'.index(scope[-1]))
                return np.ones_like(ids,bool)
            def mean(k,j):
                b=a[:,:,14*k:14*k+14]
                sel=mask(b[...,7])
                t=sel.sum(-1)
                assert np.all(t==t.flat[0]) and t.flat[0]>0
                return (b[...,j]*sel).sum((0,2))/(len(ns)*t.flat[0])
            first,fast=mean(0,1),mean(1,1)
            ps=mean(2,3)
            cnt=(a[:,:,28:42,3]*mask(a[:,:,28:42,7])).sum((0,2))
            k3=np.full(32,np.nan)
            if scope in scopes[:5]:
                b=a[:,:,28:42]
                ids=b[...,7]
                k3=balance(np.stack([np.mean(b[...,1],axis=-1,where=(ids<6)&(ids%3==j)) for j in range(3)],-1)).mean(0)
            row=[(mean(0,0)*500+mean(1,0)*150+mean(2,0)*200)/850,first,fast,mean(2,2),mean(2,1),ps,a[:,:,27,4].mean(0),fast-first,mean(2,0),cnt,k3]
            if i<4 and scope in scopes[:4]:
                gap=a[:,:,42:56,1]-a[:,:,14:28,1]
                early,late=gap[:,:,:7].mean((0,2)),gap[:,:,7:].mean((0,2))
                row.extend([early,late,late-early,mean(4,1)-mean(5,1),mean(3,1),mean(4,1)])
            else:row.extend([np.full(32,np.nan)]*6)
            groups.append(row)
        summary[scope]=dict(zip(fields,np.array(groups).transpose(1,0,2)))
    return summary
def csvs(summary,verify=False):
    table=[];paired=[]
    for name,S in summary.items():
        for i,arm in enumerate(arms):
            d=dict(scope=name,arm=arm,M=caps[i])
            table.append(dict(**d,**{k:('' if np.isnan(x[i,0]) else x[i].sum() if k=='n_pass' else x[i].mean()) for k,x in S.items()}))
            for j in range(32):
                paired.append(dict(**d,seed=j+8101,**{k:('' if np.isnan(x[i,j]) else x[i,j]) for k,x in S.items()}))
    write('summary',table,verify);write('by_seed',paired,verify)
    write('paired_holm',stat_table(summary),verify)
def analyze(verify=False):
    raw={};timing=[];detail=[];checks=0
    for exam in [False,True]:
        for i,arm in enumerate(arms if exam else arms[:4]):
            for n in (hands if exam else hands[:2]):
                with np.load(filename(exam,n,i)) as data:
                    m=data['metrics'];ns=data['ns'];sha=data['sha']
                    for phase,(l,r) in enumerate(slices(exam,i)):
                        timing.append(dict(panel='blind' if exam else 'health',arm=arm,n=n,phase=phase,group_ms=p99(ns[:,l:r]),max_life_ms=max(p99(q) for q in ns[:,l:r])))
                    if exam:raw[i,n]=m
                    checks+=int(m[...,6].sum())
                    for j,k in np.ndindex(m.shape[:2]):
                        detail.append(dict(panel='blind' if exam else 'health',arm=arm,n=n,seed=8101+j if exam else 8217+j%16,candidate='' if exam else j//16,bout=k,
                        **dict(zip(['U','K','cos','pass','active','remodel','checks','axis','ticks'],m[j,k])),sha256=sha[j,k].tobytes().hex()))
    assert checks==4*32*(3+4+4)*14*150*4
    for n in hands:write('bouts'+str(n),[r for r in detail if r['n']==n],verify)
    write('latency',timing,verify)
    csvs(summaries(raw),verify)
    return dict(cut_checks=checks,hashes=len(detail),slowest_group=max(timing,key=lambda r:r['group_ms']),max_life_p99_ms=max(t['max_life_ms'] for t in timing))
if __name__=='__main__':dump('results/analysis.json',analyze())

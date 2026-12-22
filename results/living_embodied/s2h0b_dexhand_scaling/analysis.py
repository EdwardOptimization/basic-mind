from pipeline import *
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


def stat_table(summary):
    rows=[]
    keys=['cos6D','rel_pass6D','rel_err6D','read_K','unseen_cos','unseen_pass','unseen_err','unseen_gain','learn_K2','signed_read']
    for label in ['All','Hand24']:
        def test(metric,contrast,d):
            nz,w,v,p=exact(d)
            rows.append(dict(scope=label,metric=metric,contrast=contrast,n=32,nonzero=nz,mean_delta=d.mean(),
                             median_delta=np.median(d),Wplus=w,Wminus=v,p_exact=p))
        for metric in keys+['injury_drop','recovery','repair_gap','cut_late']:
            x=summary[label][metric]
            if metric in ('rel_pass6D','unseen_pass'):
                count=(32 if metric=='rel_pass6D' else 16)*(3 if label=='All' else 1)
                x=np.rint(x*count).astype(int)
            else:count=1
            a,b,c,d=x[:4]
            for k,q in [('LocalGate',((b+d)-(a+c))/2),('PowerGrow',((c+d)-(a+b))/2),('Interaction',((d-c)-(b-a))/2),('B-A',b-a),('D-C',d-c),('D-A',d-a)]:
                test(metric,k,q/count)
            if metric not in keys:
                for i in range(4):
                    if metric!='cut_late':test(metric,arms[i]+' vs 0',x[i])
                continue
            for i,j in [(1,12),(3,13),(3,14),(3,15)]:
                test(metric,arms[i]+' vs '+arms[j],(x[i]-x[j])/count)
            for hi in (6,7):
                for lo in (4,5):
                    diff=x[hi]-x[lo];other=x[hi+4]-x[lo+4]
                    test(metric,arms[hi]+'-'+arms[lo],diff/count)
                    test(metric,arms[hi+4]+'-'+arms[lo+4],other/count)
                    test(metric,'D-C '+str(caps[hi])+'-'+str(caps[lo]),(other-diff)/count)
        for i in range(12):test('unseen_gain',arms[i]+' vs 0',summary[label]['unseen_gain'][i])
    adj=0.
    for k,r in enumerate(sorted(rows,key=lambda x:x['p_exact'])):
        adj=min(1.,max(adj,(len(rows)-k)*r['p_exact']))
        r.update(p_holm=adj,reject=int(adj<=.05))
    return rows
def summarize(m,order):
    learn=m[:,:64]
    pure=m[:,64:96]
    z=order[:,64:]
    unseen=z>=16
    def sel(x,q):return x[q].reshape(32,-1).mean(1)
    def khalf(t):return sel(learn[:,t:t+32,1],order[:,t:t+32]>=16)
    first=learn[:,:32,1][order[:,:32]>=16].reshape(32,16)
    out=dict(U=learn[:,:,0].mean(1),read_U=pure[:,:,0].mean(1),cos6D=sel(pure[:,:,2],z!=12),
             rel_pass6D=pure[:,:,4].mean(1),rel_err6D=pure[:,:,3].mean(1),read_K=pure[:,:,1].mean(1),
             signed_read=sel(pure[:,:,9],z!=12),stop_K=sel(pure[:,:,1],z==12),
             seen_cos=sel(pure[:,:,2],(z!=12)&~unseen),seen_pass=sel(pure[:,:,4],~unseen),seen_err=sel(pure[:,:,3],~unseen),
             unseen_cos=sel(pure[:,:,2],unseen),unseen_pass=sel(pure[:,:,4],unseen),unseen_err=sel(pure[:,:,3],unseen),
             learn_K1=learn[:,:32,1].mean(1),learn_K2=learn[:,32:,1].mean(1),
             unseen_early=khalf(0),unseen_late=khalf(32),unseen_gain=khalf(32)-khalf(0),
             first8=first[:,:8].mean(1),last8=first[:,8:].mean(1),
             active=learn[:,-1,5],above16=1.*(learn[:,-1,5]>16),remodel=learn[:,:,6].sum(1))
    if m.shape[1]==128:
        cut=m[:,96:,1];control=m[:,32:64,1]
        gap=cut-control
        early=gap[:,:8].mean(1)
        late=gap[:,16:24].mean(1)
        out.update(pre_cut=learn[:,24:32,1].mean(1),cut_early=cut[:,:8].mean(1),cut_late=cut[:,16:24].mean(1),
                   repair=cut[:,24:].mean(1),injury_drop=early,recovery=late-early,repair_gap=gap[:,24:].mean(1))
    return out
def analyze(verify=False):
    order=np.load('raw/blind_input.npz')['order']
    times=[]; per=[]; states=[]; summary={}; hashes=[];checks=0
    for exam in [False,True]:
        for i,a in enumerate(arms[:16 if exam else 4]):
            for n in hands[:3 if exam else 2]:
                with np.load(filename(exam,n,i)) as f:
                    m=f['metrics'];ns=f['ns']
                    checks+=int(m[:,:,7].sum())
                    for j,h in enumerate(f['sha']):
                        for k,d in enumerate(h):
                            hashes.append(dict(phase=(['pass1','pass2','read','injury'][k] if exam else 'validation'),arm=a,n=n,
                                          seed=8101+j if exam else 8217+j%16,candidate=-1 if exam else j//16,sha256=d.tobytes().hex()))
                    for l,r in slices(exam,i):
                        arr=ns[:,l:r]
                        times.append(dict(exam=int(exam),arm=a,hand=n,start=l,end=r,p99_ms=p99(arr),worst_life_p99_ms=np.quantile(arr.reshape(len(m),-1),.99,axis=1).max()/1e6))
                    if not exam:continue
                    summary[i,n]=summarize(m,order)
                    for j in range(32):
                        per.append(dict(arm=a,n=n,seed=j+8101,**{k:v[j] for k,v in summary[i,n].items()}))
                    for id in range(32):
                        r=m[:,64:96][order[:,64:]==id]
                        states.append(dict(arm=a,n=n,state=id,unseen=int(id>=16),U=r[:,0].mean(),K=r[:,1].mean(),
                                           cos6D=r[:,2].mean() if id!=12 else '',rel_err6D=r[:,3].mean(),rel_pass6D=r[:,4].mean(),signed=r[:,9].mean()))
    groups={};averages=[]
    for name,hh in [('All',hands)]+[('Hand'+str(n),[n]) for n in hands]:
        vals={k:np.stack([np.mean([summary[i,n][k] for n in hh],axis=0) for i in range(16) if k in summary[i,16]]) for k in summary[0,16]}
        groups[name]=vals
        for i,a in enumerate(arms):
            averages.append(dict(scope=name,arm=a,M=caps[i],**{k:v[i].mean() for k,v in vals.items() if len(v)>i}))
    rows=stat_table(groups)
    assert checks==4*32*(3+4+4)*24*375*4
    for name,data in [('paired_holm',rows),('p99',times),('summary',averages),('per_seed',per),('recall_states',states),('trajectory_hashes',hashes)]:
        write(name,data,verify)
    return dict(holm=len(rows),significant=sum(r['reject'] for r in rows),hashes=len(hashes),checks=checks,
        worst=max(y['p99_ms'] for y in times),worst_life=max(y['worst_life_p99_ms'] for y in times))
if __name__=='__main__':
    check('frozen','champion','blind')
    d=analyze()
    dump('results/audit.json',d)
    print(d)

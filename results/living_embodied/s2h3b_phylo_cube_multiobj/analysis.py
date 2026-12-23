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


labels=['Full','NoPlastic','WrongTarget','DoubleScale']
scopes=['All','X','Y','Z','Diagonal','+X','+Y','+Z','-X','-Y','-Z']+['d'+str(i) for i in range(8)]
def columns(m):
    # independent readouts sorted by target id
    w=np.arange(len(m))[:,None]
    first,fast,read=[z[w,np.argsort(z[:,:,7],axis=1)] for z in np.split(m,3,1)]
    assert (read[:,:,7]==np.arange(14)).all()
    passes=read[:,:6,3]
    d=dict(three=passes.reshape(-1,2,3).max(1).min(1),six=passes.min(1),npass=read[:,:,3].sum(1))
    for k,ix in zip(scopes,[slice(None),[0,3],[1,4],[2,5],slice(6,None),*[[i] for i in range(14)]]):
        r=read[:,ix]
        flip=((r[:,:,11]>0)&(r[:,:,0]==1)).astype(float)
        for key,v in [('K',r[:,:,1]),('pass',r[:,:,3]),('cos',r[:,:,2]),('U',r[:,:,0]),('Kfirst',first[:,ix,1]),('Kfast',fast[:,ix,1]),('active',r[:,:,4]),('face_change',flip),('pass_flip',flip*r[:,:,3])]:
            d[k,key]=v.mean(1)
    d['K3']=balance(read[:,:6,1].reshape(-1,2,3).mean(1))
    return d
def cutcols(m):
    d={'healthy':m[:,0,1]}
    for j,tag in [(1,''),(6,'NP_')]:
        for i,key in enumerate(['early','mid','late','repair1','repair2']):
            d[tag+key]=m[:,j+i,1]
        d[tag+'recovery_30s']=d[tag+'late']-d[tag+'early']
        d[tag+'U_cut']=m[:,j:j+3,0].mean(1)
    d['did']=d['recovery_30s']-d['NP_recovery_30s']
    d['late_gap']=d['late']-d['NP_late']
    return d
def table(data,cut,method=exact):
    rows=[]
    def add(obj,n,scope,k,contrast,x):
        count,p,m,prob=method(x)
        rows.append(dict(object=obj,hand=n,scope=scope,metric=k,contrast=contrast,mean=x.mean(),n=count,Wplus=p,Wminus=m,p_exact=prob))
    for n in [0,*hands]:
        ns=hands if not n else [n]
        def val(a,key,cap=16,mode=0):
            return np.mean([data[a,j,o,cap,mode][key] for j in ns],0)
        for o in [*objects,'UnseenBlock']:
            for key in ['K3',('All','K'),('All','pass'),('Diagonal','K'),('Diagonal','pass')]+([(s,k) for s in 'XYZ' for k in ['K','pass']]+['three','six',('All','face_change'),('All','pass_flip')] if o==cube else []):
                A,B,C,D,Z=[val(a,key) for a in range(5)]
                scope,k=key if isinstance(key,tuple) else ('All',key)
                for tag,x in [('C-A',C-A),('D-B',D-B),('D-C',D-C),('B-A',B-A),('D-Z',D-Z),('C-Z',C-Z),('Phylo-Cold',((C-A)+(D-B))/2),('Multi-Sphere',((B-A)+(D-C))/2),('interaction',(D-B)-(C-A))]:
                    add(o,n,scope,k,tag,x)
        o=cube
        for a,arm in enumerate(arms):
            caps=[0,4,8,16,32]
            for k in ['K','pass']:
                key='All',k
                for mode in range(1,4):
                    add(o,n,'All',k,arm+'-'+labels[mode],val(a,key)-val(a,key,16,mode))
                for i,j in list(zip(caps,caps[1:]))+[(caps[0],caps[-1])]:
                    add(o,n,'All',k,f'{arm} M{j}-M{i}',val(a,key,j)-val(a,key,i))
            for k in ['recovery_30s','NP_recovery_30s','did','late_gap']:
                x=np.mean([cut[a,j][k] for j in ns],0)
                add(o,n,'Cut',k,arm,x)
    p=np.array([r['p_exact'] for r in rows])
    order=np.argsort(p)
    h=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(rows),0,-1)))
    for i,q in zip(order,h):rows[i].update(p_holm=q,reject=int(q<=.05))
    return rows
def analyze(verify=False):
    data={};cut={};timing=[];total=0;detail=[];checks=0
    for e in range(3):
        for case in cases(e):
            a,n,o,cap,mode,c=case
            path=filename(e,case)
            with np.load(path) as f:
                m=f['metrics'];ns=f['ns'];sha=f['sha']
            total+=sha.shape[0]*sha.shape[1]
            checks+=int(m[:,:,6].sum())
            timing.append(dict(file=path.name,p99_ms=np.percentile(ns,99)*1e-6,worst_life_p99_ms=np.percentile(ns,99,axis=1).max()*1e-6))
            for i,z in enumerate(m):
                for j,r in enumerate(z):
                    detail.append(dict(file=path.name,seed=i+(8501 if e else 8601),bout=j,axis=int(r[7]),U=r[0],K=r[1],cos=r[2],strict=int(r[3]),active=int(r[4]),cut_checks=int(r[6]),flips=int(r[11]),sha256=sha[i,j].tobytes().hex()))
            if e==1:data[a,n,o,cap,mode]=columns(m)
            if e==2:cut[a,n]=cutcols(m)
    assert checks==5*32*(3+4+4)*6000*2
    for start in range(0,len(detail),75000):write(f'bouts_{start//75000:02}',detail[start:start+75000],verify)
    del detail
    write('latency',timing,verify)
    sums=[]
    for a,n,o,cap,mode in list(data):
        if n!=16:continue
        for j in [0,*hands]:
            vs=[data[a,h,o,cap,mode] for h in (hands if not j else [j])]
            for scope in scopes:
                row=dict(arm=arms[a],hand=j,object=o,capacity=cap,mode=labels[mode],scope=scope)
                for key in vs[0]:
                    if isinstance(key,tuple) and key[0]!=scope:continue
                    name=key[1] if isinstance(key,tuple) else key
                    row[name]=np.mean([v[key] for v in vs]) if isinstance(key,tuple) or scope=='All' else ''
                    if o!=cube and name in ('face_change','pass_flip'):row[name]=''
                sums.append(row)
    write('summary',sums,verify)
    rec=[];raw=[]
    for a,n in itertools.product(range(5),[0,*hands]):
        z=[cut[a,j] for j in (hands if not n else [n])]
        rec.append(dict(arm=arms[a],hand=n,**{k:np.mean([v[k] for v in z]) for k in z[0]}))
        if n:
            for i in range(32):raw.append(dict(arm=arms[a],hand=n,seed=i+8501,axis=i%6,**{k:v[i] for k,v in z[0].items()}))
    write('recovery',rec,verify);write('recovery_seed',raw,verify)
    rows=table(data,cut)
    write('paired_holm',rows,verify)
    r=dict(hashes=total,checks=checks,files=len(timing),tests=len(rows),significant=sum(row['reject'] for row in rows),worst_p99_ms=max(v['worst_life_p99_ms'] for v in timing))
    if verify:assert json.loads(Path('results/counts.json').read_text())==r
    else:dump('results/counts.json',r)
    return data,cut,rows
if __name__=='__main__':
    unlock();analyze()

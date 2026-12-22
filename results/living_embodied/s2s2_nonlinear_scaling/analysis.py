import runtime
from statistics_plan import variants,family,scopes,np
from pathlib import Path
import json,csv
def table(path,rows,verify):
    import io
    fp=io.StringIO()
    w=csv.DictWriter(fp,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    data=fp.getvalue().encode()
    file=Path('results/'+path+'.csv')
    if verify:assert file.read_bytes()==data,path
    else:file.write_bytes(data)

def metrics(data,subset):
    y=data['blocks']
    n=y.shape[1]//3
    p,q,r=np.split(y,3,axis=1)
    mask=subset.reshape(len(y),3,n)
    def avg(a,i):
        den=mask[:,i].sum(1)
        assert (den>0).all()
        return np.where(mask[:,i],a,0).sum(1)/den
    return dict(U=(375*avg(p[:,:,0],0)+100*avg(q[:,:,0],1)+200*avg(r[:,:,0],2))/675,
        U_read=avg(r[:,:,0],2),K_first=avg(p[:,:,1],0),K_fast=avg(q[:,:,1],1),
        cos_read=avg(r[:,:,2],2),K_read_signed=avg(r[:,:,1],2),
        pass_read=avg((r[:,:,1]>=.2)&(r[:,:,2]>=.5),2),
        K_damage=p[:,n//2:,1].mean(1),active=p[:,-1,3],active_read=r[:,-1,3],
        residual=y[:,:,4].sum(1),trunk=y[:,:,5].sum(1))
def rank_reference(x):
    # Enumerate the two halves independently and count pairs in the lower tail.
    x=[float(a) for a in x if a]
    r=[1+sum(abs(b)<=abs(a) for b in x)+sum(abs(b)<abs(a) for b in x) for a in x]
    w=sum(i for i,a in zip(r,x) if a>0)
    t=min(w,sum(r)-w)
    def sums(seq):
        v=np.zeros(1,dtype=int)
        for k in seq:v=np.concatenate((v,v+k))
        return np.sort(v)
    a,b=sums(r[::2]),sums(r[1::2])
    return len(r),w/2,min(1.,2*int(np.searchsorted(b,t-a,side='right').sum())/(1<<len(r)))
def analyze(bodies,verify=False):
    data={}
    audits=[]
    trace_rows=[]
    for suite in ('core','external'):
        for body in bodies:
            for name in variants:
                with np.load(f'raw/{suite}_{body}_{name}.npz') as z:
                    plans=z['plans']
                    n=plans.shape[1]//3
                    allrows=np.ones(plans.shape[:2],bool)
                    data[suite,body,name]=metrics(z,allrows)
                    if suite=='core':
                        seen=np.count_nonzero(plans[:,:,:3],axis=2)==1
                        assert (seen[:,:18].all() and not seen[:,18:36].any() and (seen.sum(1)==54).all())
                        for key,mask in [('novel',~seen),('seen',seen)]:
                            data[key,body,name]=metrics(z,mask)
                    c=z['checks']
                    audits.append(dict(suite=suite,body=body,variant=name,p99_us=c[:,4].max(),max_us=c[:,5].max(),
                          cuts=int(c[:,2].sum()),torque=c[:,0].max(),substeps=int(c[:,3].sum())))
                    if suite=='core':
                        h=z['trace']
                        for i,t in enumerate(np.cumsum([375]*n+[100]*n+[200]*n)):
                            trace_rows.append(dict(body=body,variant=name,bout=i+1,seconds=t/50,active=h[:,t-1,0].mean(),
                                U=z['blocks'][:,i,0].mean(),res=z['blocks'][:,i,4].mean(),trunk=z['blocks'][:,i,5].mean()))
    by={}
    summary=[]
    paired=[]
    groups={'all':('core',bodies),'seen':('seen',bodies),'novel':('novel',bodies),'transfer':('core',bodies[-1:]),
            'new_physics':('external',bodies),'train_bodies':('core',bodies[:2])}
    for suite in ['core','external']:
        for b in bodies:groups[suite+'_'+b]=(suite,[b])
    for scope,(key,bs) in groups.items():
        for name in variants:
            rows=[data[key,b,name] for b in bs]
            v=by[scope,name]={k:np.mean([r[k] for r in rows],axis=0) for k in rows[0]}
            for i in range(32):paired.append(dict(scope=scope,variant=name,seed=8101+i,**{k:u[i] for k,u in v.items()}))
            summary.append(dict(scope=scope,variant=name,**{k:u.mean() for k,u in v.items()},
                    **{k+'_se':u.std(ddof=1)/np.sqrt(32.) for k,u in v.items()}))
    table('per_seed',paired,verify)
    table('summary',summary,verify)
    table('trajectories',trace_rows,verify)
    table('timing',audits,verify)
    comparisons=family(by)
    if verify:
        from statistics_plan import contrasts
        ranks=[rank_reference(x) for *_,x in contrasts(by)]
        order=np.argsort([p for n,w,p in ranks])
        adjusted=np.zeros(len(ranks))
        adjusted[order]=np.minimum(1.,np.maximum.accumulate([ranks[j][2]*(len(order)-i) for i,j in enumerate(order)]))
        for (n,w,p),q,row in zip(ranks,adjusted,comparisons):
            assert (n,w,p,q,int(q<=.05))==(row['nonzero'],row['Wplus'],row['p'],row['holm'],row['reject'])
    table('paired_holm',comparisons,verify)
    return dict(tests=len(comparisons),worst_p99_us=max(r['p99_us'] for r in audits),
       cut_checks=sum(r['cuts'] for r in audits),max_torque=max(r['torque'] for r in audits),substeps=sum(r['substeps'] for r in audits))

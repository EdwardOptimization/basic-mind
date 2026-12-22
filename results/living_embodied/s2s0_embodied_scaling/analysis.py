import runtime
from study import *
import itertools,math
from functools import lru_cache
BODIES=('quad','crawler','hex')
def rows(path):
    with open(path) as f:return list(csv.DictReader(f))
@lru_cache(None)
def distribution(ranks):
    ways=np.zeros(1+sum(ranks),np.int64);ways[0]=1
    for x in ranks:ways[x:]+=ways[:-x].copy()
    return ways.cumsum()
def wilcoxon(diff):
    d=diff[diff!=0]
    a=np.abs(d)
    v=np.sort(a)
    ranks=np.searchsorted(v,a,'left')+1+np.searchsorted(v,a,'right')
    pos=ranks[d>0].sum();neg=ranks[d<0].sum()
    w=int(min(pos,neg))
    p=min(1.,int(distribution(tuple(sorted(ranks)))[w])*2./(1<<len(a)))
    return len(a),w/2,p
def collect(write=False):
    data={};perf=[];audit=[];curves=[];segments=[];totals=[]
    for name in ALL:
        data[name]=[]
        for body in BODIES:
            path=f'raw/blind_{body}_{name}.npz'
            with np.load(path) as f:
                b=f['bouts']
                if write:
                    time=f['time_us'];tr=f['trace']
                    perf.append([body,name,*np.percentile(time,[50,99,100]),b[:,:,9].sum(),b[:,:,10].max()])
                    for i,k in enumerate(f['sha']):
                        audit.append([body,name,8101+i,*[s.tobytes().hex() for s in k]])
                        totals.append([body,name,8101+i,tr[i,15999,0],tr[i,:,1].sum(),(np.argmax(tr[i,:,0]>16)*.02 if (tr[i,:,0]>16).any() else '')])
            data[name].append(b)
            if write:
                for j in range(96):
                    phase=['learn','fast','read'][j//32]
                    curves.append([body,name,phase,1+j%32,*b[:,j,1:8].mean(0)])
                    for i in range(32):
                        segments.append([body,name,8101+i,phase,1+j%32,*b[i,j]])
        data[name]=np.stack(data[name])
    if write:
        table('results/timing.csv','body variant p50_us p99_us max_us torque_checks torque_max',perf)
        table('results/trajectory_hashes.csv','body variant seed learn fast read',audit)
        table('results/active.csv','body variant seed active remodel_sum seconds_above16_first',totals)
        table('results/learning_curve.csv','body variant phase bout K cos first_K late_K remodel_sum active_end active_mean',curves)
        table('results/bouts.csv','body variant seed phase bout U K cos early_K late_K remodel_sum active_end active_mean pass checks torque ticks vx vy ax ay',segments)
    return data
def metrics(b,subset):
    p,f,r=np.split(b,3,axis=2)
    def extract(x):
        diag=(x[:,:,:,12]!=0)&(x[:,:,:,13]!=0)
        if subset=='all':return x
        mask=diag if subset=='novel' else ~diag
        assert (mask.sum(2)==16).all()
        return x[mask].reshape(3,32,16,16)
    a,u,z=map(extract,(p,f,r))
    def m(x,k):return x[:,:,:,k].mean(2)
    return dict(K_learn=m(a,1),K_early=m(a,3),K_late=m(a,4),K_fast=m(u,1),fast_early=m(u,3),
        revisit_gain=m(u,3)-m(a,4),cos_read=m(z,2),K_read_signed=m(z,1),pass_read=m(z,8),
        active=f[:,:,-1,6],above16=(f[:,:,-1,6]>16).astype(float),remodel=a[:,:,:,5].sum(2)+u[:,:,:,5].sum(2),
        U=(m(a,0)*375+m(u,0)*125+m(z,0)*200)/700)
def contrasts():
    for arm in 'CD':
        for lo,hi in itertools.combinations(CAPS,2):
            a,b=arm+str(hi),arm+str(lo)
            yield a+'-'+b,{a:1,b:-1}
    for cap in ['16','32']:
        c,d='C'+cap,'D'+cap
        yield 'local'+cap,{'B':.5,d:.5,'A':-.5,c:-.5}
        yield 'grow'+cap,{d:.5,c:.5,'A':-.5,'B':-.5}
        yield 'interaction'+cap,{d:1,c:-1,'B':-1,'A':1}
        for a,b in [(c,'A'),(d,'B'),(d,c),(d,'A'),(c,'B')]:yield a+'-'+b,{a:1,b:-1}
    yield 'B-A',{'B':1,'A':-1}
    for n in CONTROLS:
        key='B' if n[0]=='B' else 'D16'
        yield key+'-'+n,{key:1,n:-1}
def statistics(data,test=wilcoxon,write=False):
    result=[];summary=[]
    for subset in ['all','novel','seen']:
        met={k:metrics(v,subset) for k,v in data.items()}
        for i,body in enumerate((*BODIES,'pooled')):
            def group(x):return x[i] if i<3 else x.mean(0)
            for name,mm in met.items():
                summary.append([body,subset,name,*[group(x).mean() for x in mm.values()]])
            if subset=='seen':continue
            def add(label,key,d):
                d=group(d)
                result.append([body,subset,label,key,d.mean(),np.median(d),int((d>0).sum()),*test(d)])
            for label,terms in contrasts():
                for key in ['K_fast','K_read_signed','cos_read','pass_read','revisit_gain']:
                    add(label,key,sum(v*met[k][key] for k,v in terms.items()))
            for k,h in zip(MAIN,HURT):
                gap={key:met[h][key]-met[k][key] for key in ['K_learn','K_fast','K_read_signed']}
                if subset=='all':
                    gap['K_learn']=met[h]['K_learn']*2-2*met[k]['K_learn']
                for key in ['K_fast','K_read_signed']:add(h+'-'+k,key,gap[key])
                if subset=='novel':
                    add(h+'-'+k,'injury',gap['K_learn'])
                    add(h+'-'+k,'recovery_change',gap['K_fast']-gap['K_learn'])
    m=len(result);adj=0.
    for i,row in enumerate(sorted(result,key=lambda r:r[-1])):
        adj=max(adj,min(1.,(m-i)*row[-1]))
        row.extend([adj,int(adj<=.05)])
    if write:
        table('results/summary.csv','body subset variant '+' '.join(met['A']),summary)
        table('results/paired_holm.csv','body subset contrast metric mean_delta median_delta positive n_nonzero W p p_holm significant',result)
        dump('results/statistics.json',dict(family=m,significant=sum(r[-1] for r in result),two_sided=True,zero='discard',ties='midrank',unit='seed'))
    return result
if __name__=='__main__':
    permit()
    statistics(collect(True),write=True)

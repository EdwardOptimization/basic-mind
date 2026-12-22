from formal import *
from statistics_plan import *
def write(name,rows):
    with open('results/'+name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def measure(blocks,plans,novel):
    p,f,r=np.split(blocks,3,axis=1)
    def ave(x,phase):
        if not novel:return x.mean(1)
        mask=np.all(plans[:,phase*32:(phase+1)*32,:2]!=0,axis=2)
        assert (mask.sum(1)==16).all()
        return x[mask].reshape(32,16).mean(1)
    return dict(K_learn=ave(p[:,:,1],0),K_damage=p[:,16:,1].mean(1),
        K_fast=ave(f[:,:,1],1),cos_read=ave(r[:,:,2],2),K_read_signed=ave(r[:,:,1],2),
        pass_read=ave((r[:,:,2]>.5)&(r[:,:,1]>0),2),pass_S0=ave((r[:,:,2]>=.5)&(r[:,:,1]>=.2),2),
        U_fast=ave(f[:,:,0],1),U_read=ave(r[:,:,0],2),active=p[:,-1,3]*0+f[:,-1,3],
        multi=(f[:,-1,3]>1)*1.,res_work=blocks[:,:,4].sum(1),shared_work=blocks[:,:,5].sum(1))

def collect(export):
    by={};tables=[];seeds=[];timing=[]
    for body in bodies:
        if export:
            fp=open('results/states_'+body+'.csv','w',newline='')
            w=csv.writer(fp);w.writerow('variant seed phase bout heading slope U K cos active res_work shared_work'.split())
        for name in variants:
            with np.load(f'raw/blind_{body}_{name}.npz') as raw:
                b=raw['blocks'];p=raw['plans'];c=raw['checks']
                if export:
                    h=np.rint(np.rad2deg(np.arctan2(p[:,:,1],p[:,:,0]))).astype(int)%360
                    slopes=np.array(['+X','-X','+Y','-Y'])[2*(p[:,:,3]!=0)+(p[:,:,2:].sum(2)<0)]
                    for i,j in np.ndindex(32,96):
                        w.writerow([name,i+8101,('learn','fast','read')[j//32],j%32,h[i,j],slopes[i,j],*b[i,j]])
                    for i,stats in enumerate(c):
                        timing.append(dict(body=body,variant=name,seed=i+8101,p99_us=stats[4],max_us=stats[5],broken_checks=int(stats[2]),torque=stats[0],theta=stats[6],bal=stats[7]))
                for novel in [False,True]:
                    by[body+('_novel' if novel else ''),name]=measure(b,p,novel)
        if export:fp.close()
    for name in variants:
        for name0,subset in [('all',''),('novel','_novel'),('train_bodies','')]:
            values=[by[body+subset,name] for body in (bodies[:2] if name0=='train_bodies' else bodies)]
            by[name0,name]={k:np.mean([v[k] for v in values],0) for k in values[0]}
        by['transfer',name]=by['hex',name]
    if export:
        for (scope,name),d in by.items():
            tables.append(dict(scope=scope,variant=name,**{k:x.mean() for k,x in d.items()},**{k+'_se':x.std(ddof=1)/np.sqrt(32) for k,x in d.items()}))
            for i in range(32):
                seeds.append(dict(scope=scope,variant=name,seed=i+8101,**{k:x[i] for k,x in d.items()}))
        write('summary',tables);write('seeds',seeds);write('timing',timing)
    return by
if __name__=='__main__':
    permit()
    by=collect(True)
    rows=family(by)
    write('paired_holm',rows)
    print(len(rows),sum(x['reject'] for x in rows))
    for scope in scopes:
        for m in ladder['D']:
            d=by[scope,'D'+str(m)]
            print(scope,m,*(round(d[k].mean(),6) for k in ('active',*metrics)))

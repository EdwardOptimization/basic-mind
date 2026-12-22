"""Run after the sealed native exam. Exact tie handling for discrete outcomes."""
import runtime
from pipeline import arms, fields, directions, dump, check, digest, loadgenes
import numpy as np
from pathlib import Path
import csv,json

effects={
 "Emergent-Move":(-.5,.5,-.5,.5,0,0),
 "NoPhysicsConst":(-.5,-.5,.5,.5,0,0),
 "Interaction":(1,-1,-1,1,0,0),
 "B-A":(-1,1,0,0,0,0),
 "C-A":(-1,0,1,0,0,0),
 "D-A":(-1,0,0,1,0,0),
 "D-B":(0,-1,0,1,0,0),
 "D-C":(0,0,-1,1,0,0),
 "A-A_NoPlastic":(1,0,0,0,-1,0),
 "D-D_NoPlastic":(0,0,0,1,0,-1)
}

def signed(d):
    x=d[d!=0]
    a=np.abs(x)
    # Doubled midrank, so integer polynomial exponents include all ties.
    r=(a[:,None]>a).sum(1)*2+(a[:,None]==a).sum(1)+1
    p=int(r[x>0].sum()); m=int(r[x<0].sum())
    ways=np.array([1],dtype=np.int64)
    for k in r:
        ways=np.pad(ways,(0,k))+np.pad(ways,(k,0))
    assert int(ways.sum())==2**len(x)
    prob=min(1.,int(ways[:min(p,m)+1].sum())*2/2**len(x))
    return dict(n_nonzero=len(x),W_plus=p/2,W_minus=m/2,p=prob)

def tests(metrics):
    rows=[]
    for key,(matrix,denom) in metrics.items():
        assert matrix.shape==(6,32) and np.isfinite(matrix).all()
        for name,v in effects.items():
            delta=(np.array(v)@matrix)/denom
            rows.append(dict(metric=key,contrast=name,n=32,mean_diff=np.mean(delta),
                         median_diff=np.median(delta),**signed(delta)))
    assert len(rows)==100
    prev=0.
    for i,r in enumerate(sorted(rows,key=lambda r:r['p'])):
        prev=max(prev,min(1.,(100-i)*r['p']))
        r.update(p_holm=prev,reject=int(prev<=.05),direction_agrees=int((r['W_plus']-r['W_minus'])*r['mean_diff']>0))
    return rows

def table(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def trajectory():
    data=list(csv.DictReader(open('results/evolution.csv')))
    out={}
    for a in 'ABCD':
        out[a]=[]
        for rep in ('0','1'):
            subset=[r for r in data if r['arm']==a and r['rep']==rep]
            tr={k:np.array([float(r[k]) for r in subset]) for k in
                ['mean_radius','champion_radius','fraction_gt1','mean_sigma','champion_sigma','fraction_linear_gt1','mean_linear']}
            assert len(subset)==60
            out[a].append(dict(first_mean_gt1=next((i for i,x in enumerate(tr['mean_radius']) if x>1),None),
                first_majority=next((i for i,x in enumerate(tr['fraction_gt1']) if x>.5),None),
                **{k:[v[0],v[-1]] for k,v in tr.items()}))
    return out

def analyze(rec,probe,root='results'):
    root=Path(root)
    recall=probe[...,:42].reshape(6,32,5,6,7)
    up,rho,V,M,var=[rec[...,i] for i in [3,4,5,6,7]]
    K=rho*V
    storm=up[...,20:40].min(-1)
    windows={k:var[...,lo:hi].mean(-1) for k,lo,hi in [
        ('I',0,10),('P',50,60),('W',60,70),('late',260,270),('J',290,300),('R',300,330)]}
    I,P,W,late,J,R=[a.mean(-1) for a in windows.values()]
    # For finite bounded genes, |r|<=1 and b is bounded, thus sigma>0.
    assert (P>0).all() and (J>0).all()
    metrics=dict(hit6=(recall[...,6].sum((2,3)),30),cos6=(recall[...,3].mean((2,3)),1),
       waypoint_pass=(probe[...,45].sum(2),5),waypoint_mm_s=(probe[...,42].mean(2),1),
       Hex12_pass=(probe[:,:,4,45],1),upright=(up.sum((2,3)),1650),storm_survival=(storm.sum(2),5),
       K_obs_270=(K[...,269].mean(2),1),wake_ratio=(W/P,1),quiet_ratio=(I/P,1))
    paired=tests(metrics)
    table(root/'paired_holm.csv',paired)
    coverage=[];ondemand=[];waypoint=[]
    for i in np.ndindex(6,32,5):
        a,s,f=i
        keys=dict(arm=arms[a],seed=8101+s,arena=fields[f])
        coverage.append(dict(**keys,upright=up[i].mean(),storm_survival=storm[i],
            injured_upright=up[i][60:300].mean(),repair_upright=up[i][300:].mean(),
            rho_270=rho[i][269],V_270=V[i][269],K_obs_270=K[i][269],points_270=M[i][269],
            **{'sigma2_'+k:v[i] for k,v in windows.items()},
            wake_ratio=windows['W'][i]/windows['P'][i],quiet_ratio=windows['I'][i]/windows['P'][i],
            repair_drop=windows['J'][i]-windows['R'][i],repair_ratio=windows['R'][i]/windows['J'][i]))
        for k,name in enumerate(directions):
            x,y,z,cos,err,u,h=recall[i][k]
            ondemand.append(dict(**keys,direction=name,z0=x,z1=y,z2=z,cosine=cos,error=err,upright=u,hit=h))
        mm,capt,u,p=probe[i][42:46]
        waypoint.append(dict(**keys,mm_s=mm,captures=int(capt),upright=u,passed=p))
    for name,rows in [('coverage',coverage),('ondemand',ondemand),('zeroshot_waypoint',waypoint)]:
        table(root/('blind_'+name+'.csv'),rows)
    summary=dict(arms={},family_size=100,alpha=.05,paired_seeds=32,training_lives=983040,
                 native_selection=1024,blind_lives=960,clones=1920,trajectory=trajectory(),
                 significant=[r for r in paired if r['reject']])
    for a,name in enumerate(arms):
        j=[0,1,2,3,0,3][a]
        gene=loadgenes()[j]
        b=2*np.tanh(gene.astype('d')/2)
        gate=lambda t:.5+.5*np.tanh(t)
        q=gate(b[52]-.26)
        radius=.50+.95*q if j%2 else 1.035+.39*q
        mix=.53+.465*gate(.54+b[54]);angle=.19+.65*gate(b[53]-.15)
        summary['arms'][name]=dict(**{k:(v[a]/d).mean() for k,(v,d) in metrics.items()},
            champion_radius=radius,linear_modulus=np.hypot(1-mix+mix*radius*np.cos(angle),mix*radius*np.sin(angle)),
            gene_sha256=digest(gene),wake_median=np.median(W[a]/P[a]),quiet_median=np.median(I[a]/P[a]),
            repair_ratio_median=np.median(R[a]/J[a]),repair_drop=(J[a]-R[a]).mean(),
            sigma2={k:v[a].mean() for k,v in windows.items()},injured_upright=up[a,...,60:300].mean(),
            repair_upright=up[a,...,300:].mean(),captures_per_life=probe[a,...,43].mean(),
            captures=int(probe[a,...,43].sum()),Hex12_mm_s=probe[a,:,4,42].mean(),
            Hex12_captures=int(probe[a,:,4,43].sum()),Hex12_hit6=recall[a,:,4,:,6].mean(),
            direction_hits=dict(zip(directions,recall[a,...,6].mean((0,1)))),
            arena={field:dict(hit6=recall[a,:,f,:,6].mean(),cos6=recall[a,:,f,:,3].mean(),
                pass_rate=probe[a,:,f,45].mean(),mm_s=probe[a,:,f,42].mean(),upright=up[a,:,f].mean(),
                storm_survival=storm[a,:,f].mean(),captures=int(probe[a,:,f,43].sum()))
                for f,field in enumerate(fields)})
    dump(root/'summary.json',summary)
    return summary

if __name__=='__main__':
    check('initial','training','native','frozen','stage2')
    raw=np.load('raw/blind.npz')
    rec=np.load('tmp/records.npy')
    assert digest(rec)==json.load(open('raw/blind.json'))['sha'][1]
    analyze(rec,raw['probe'])

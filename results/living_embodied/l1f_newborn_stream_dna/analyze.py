import json,hashlib,itertools
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,ttest_1samp
from lives import *

def contrast(rows):
    out=[]
    for m in range(3):
        def get(a,k):
            return np.array([r[k] for r in rows if r['mode']==m and r['arm']==a],float)
        for k,b,k2 in [('late_mm_s',ARMS[0],'early_mm_s')]+[(k,a,k) for k in ('late_mm_s','s1_caps','flip1') for a in ARMS[1:]]:
            d=get(ARMS[0],k)-get(b,k2)
            t=1. if not d.any() else float(ttest_1samp(d,0).pvalue)
            y=d[d!=0];r=rankdata(abs(y))
            obs=abs(np.sign(y)@r)
            perms=np.array(list(itertools.product([-1,1],repeat=len(y))))
            p=np.mean(abs(perms@r)>=obs)
            out.append(dict(mode=m,metric=k,vs=b,other_metric=k2,n=4,difference=d.mean(),p_t=t,p_w=p))
    for k in ('p_t','p_w'):
        high=0.
        for i,row in enumerate(sorted(out,key=lambda a:a[k])):
            high=max(high,min(1.,row[k]*(len(out)-i)));row[k+'_holm']=high
    for row in out:row['dual']=int(max(row['p_t_holm'],row['p_w_holm'])<.05)
    return out

def analyze():
    rows=[];gates=[];curves=[]
    for m in range(3):
        groups={}
        for arm in ARMS:
            sample=[]
            for s in DEV:
                p=path(m,arm,s)
                x=np.load(p+'.npz')['metrics']
                a=json.load(open(p+'.json'))
                r=summary((m,arm,s),x,a)
                rows.append(r);sample.append(r)
            groups[arm]={k:float(np.mean([r[k] for r in sample])) for k in sample[0] if k not in ['mode','arm','seed','t1_s','t2_s','recovery1_mm_s','recovery2_mm_s']}
        a,b,c=groups.values()
        arch=np.load('raw/evo%d_archive.npz'%m)
        for i,(t,v) in enumerate(zip(arch['training'],arch['validation'])):
            curves.append(dict(mode=m,gen=i,train_mean=t[:,:,0].astype(float).mean(),train_best=t[:,:,0].astype(float).mean(1).max(),validation_fitness=v[:,0].astype(float).mean(),validation_speed=v[:,1].astype(float).mean()))
        gain=curves[-1]['validation_speed']-curves[-13]['validation_speed']
        diff=a['late_mm_s']-b['late_mm_s']
        gates.append(dict(mode=m,arms=groups,delta_babble=diff,validation_gain=gain,
                       A=a['late_mm_s']>=40 and a['s1_caps']>=3 and diff>=20,
                       B=a['flip1']>=.5 and a['flip1']>b['flip1'],
                       C=bool(gain>=5 and all(a[k]>c[k] for k in ('late_mm_s','s1_caps','flip1'))),
                       candidate_f32_sha256=hashlib.sha256(arch['champions'][-1].tobytes()).hexdigest()))
    write('evolution',curves);write('summary',rows);write('contrasts',contrast(rows))
    assert not any(r['A'] and r['B'] and r['C'] for r in gates)
    json.dump(dict(status='STOP_PRE_GATE',formal_n=0,dev_seeds=DEV,attempts=gates),open('results/pregate.json','w'),indent=2)
    replays=json.load(open('results/replays.json'))
    json.dump(dict(flow='DEV ONLY',formal_lives=0,dev_lives=len(rows),steps=len(rows)*END,substeps=len(rows)*END*4,
        dna_bytes=160,obs_dim=38,batch=1,initial_deterministic_norm=0,ppo=0,pca=0,backward=0,autograd_grad=0,
        training_seeds=list(range(1,17)),dev_seeds=DEV,max_life_p99_ms=max(a['p99_ms'] for a in replays),
        dead_shadow_substeps=sum(a['shadow_steps'] for a in replays),gear=0,damping=10,peak_dead_torque=0.,
        bit_differences=sum(a['bit_diff'] for a in replays),torque_noise_hash_matches=len(replays),
        max_initial_ncon=0,flip_phase_min_gap_m=min(a['min_gap_m'] for a in replays),max_up=max(a['peak_up'] for a in replays),
        flip_leg_contacts=sum(a['contacts'] for a in replays),detail='replays.json',science='STOP_PRE_GATE'),open('results/audit.json','w'),indent=2)
if __name__=='__main__':analyze()

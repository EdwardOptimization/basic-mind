"""After-lock descriptive decompositions, from complete frozen outcome rows only.
No additional hypothesis test. Every world enters regardless of survival.
"""
import numpy as np
from pedigree import csvtext
from stats import cell,avg
from design import LOADS,CAPS,unpack
from benchmark import plans,SCORE
def components(q):
    x=dict(positive_flux=q['income'],osmotic=-q['loss'],motor=-q['motor'],basal=-51*q['ticks'],
           tissue=-q['rent'],collision=-q['hurt'])
    x['death_floor']=q['final_e']-41000-sum(x.values())
    x['surplus_floor']=np.maximum(41000-q['final_e'],0)
    assert np.all(x['death_floor']>=0) and np.all(x['death_floor'][q['alive']==1]==0)
    assert np.array_equal(sum(x.values()),q['R'])
    return x
def pair(k,tag,a,b):
    assert np.array_equal(a['seed'],b['seed'])
    x,y=components(a),components(b)
    change={m:avg(x[m]-y[m]) for m in x}
    r=a['R']-b['R']
    assert avg(r)==sum(change.values())
    groups={}
    for l,v in [('both', (a['R']>0)&(b['R']>0)),('gain',(a['R']>0)&(b['R']==0)),
                ('lost',(a['R']==0)&(b['R']>0)),('neither',(a['R']==0)&(b['R']==0))]:
        groups[l+'_count']=int(v.sum());groups[l+'_share']=avg(r*v)
    assert sum(groups[l+'_share'] for l in ('gain','lost','both','neither'))==avg(r)
    return dict(world=k,contrast=tag,n=len(a),delta_R=avg(r),**change,**groups,
        delta_survivors=int((a['alive']-b['alive']).sum()),delta_cells=avg(a['cells']-b['cells'])/768,
        delta_crossings=avg(a['visits']-b['visits']),delta_firsthalf=avg(a['early']-b['early']),
        delta_secondhalf=avg(a['late']-b['late']),delta_penalized_time=avg(a['latency']-b['latency']))
def extra(y):
    pairs=[];timing=[];lineage=[]
    for k in LOADS:
        for j,x in enumerate(y[k]):
            timing.append(dict(load=k,cap=CAPS[j],n=len(x),alive_96=int((x['blockE3']>0).sum()),
                gained_96=int(((x['first_g']>0)&(x['first_g']<=96)).sum()),
                stable_96=int((x['latency']==96).sum()),stable_survived=int((x['latency']<=768).sum()),
                reached_before_censor=int((x['stable']>0).sum()),mean_or_800=avg(x['latency']),
                visits=avg(x['visits']),mean_max_N=avg(x['peak']),maxed=int((x['peak']==CAPS[j]).sum()),
                mean_early_units=avg(x['early'])/384,mean_late_units=avg(x['late'])/384,
                **{f'live_N_{i}':avg(x[f'blockN{i}'])/96 for i in range(1,9)}))
            if j>=4:
                pairs.append(pair(k,f'{CAPS[j]}-16',x,y[k][3]))
                if k in ('L3','L4'):
                    for arm in ('Silent','Freeze96','Fixed','Isolate','Random'):
                        pairs.append(pair(k,f'{CAPS[j]}-{arm}',x,y[arm+'.'+k][j-4]))
        for site in range(1,9):
            q=y[f'Island{site}.{k}']
            delta=q['R'].mean(1)-avg(q['R'][3])
            lineage.append(dict(load=k,island=site,**{f'delta_{c}':float(d) for c,d in zip(CAPS,delta)}))
    for w in (0,1):
        for name in ['Load','PriorKernel','CleanNew','CleanPrior']:
            pairs.append(pair(['10b_clean','L4'][w],name+'_C11-C10c',cell(y,name,w,0),cell(y,name,w,1)))
    return {'accounting.csv':csvtext(pairs),'timing.csv':csvtext(timing),'island_contrasts.csv':csvtext(lineage)}
if __name__=='__main__':
    y=unpack(plans(),(SCORE/'outcomes.bin').read_bytes())
    for name,s in extra(y).items():
        with (SCORE/name).open('x') as f:f.write(s)

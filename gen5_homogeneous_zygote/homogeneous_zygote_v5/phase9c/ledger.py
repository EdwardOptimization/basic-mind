"""Accounting decomposition on immutable observations. Never used by any controller."""
from benchmark import plans,unpack,SCORE
from pedigree import csvtext
from panels import CAPS
import numpy as np
def parts(y):
    result=[];routes=[]
    for w in ('W3','W4'):
        for i,cap in enumerate(CAPS):
            a=y[w][0,i];q=y[w][0,2]
            delta=lambda x,b:float((x-b).mean())
            r1=np.maximum(0,a['energy']-41000+np.where(a['alive'],a['rent']-q['rent'],0))
            result.append(dict(mode=w,cap=cap,n=len(a),R=a['R'].mean(),R16=q['R'].mean(),
                R_gap=delta(a['R'],q['R']),gross_delta=delta(a['energy'],q['energy']),
                intact_delta_cal=delta(a['hard']*a['calories'],q['hard']*q['calories']),
                acid_delta_penalty=delta(a['acid']*a['calories'],q['acid']*q['calories']),
                film_delta=delta(a['taste']*380-a['sour']*550,q['taste']*380-q['sour']*550),
                extra_organization=delta(a['rent'],q['rent']),extra_motion=delta(a['motor'],q['motor']),
                extra_hurt=delta(a['hurt'],q['hurt']),delta_if_live_charged_16_bill=delta(r1,q['R']),
                same_bill_only=float(r1.mean()),survivors=int(a['alive'].sum()),
                reached_cap=int((a['peak']==cap).sum()),gained_before_growth=int(((a['first_profit']>0)&(a['first_profit']<a['age_to_growth'])).sum())))
    for key,a in [(k,y[k]) for k in ('barren','solo.0','pvp.0','solo.6','pvp.6','solo.16','pvp.16','solo.23','pvp.23')]:
        for name,sub in [('all',a),('positive',a[a['R']>0])]:
            if not len(sub):continue
            hits=sub['crushed']+sub['hard']
            routes.append(dict(group=key,subset=name,n=len(sub),six_peripheral=int((sub['peak_bands']==6).sum()),
                 six_connected=int((sub['path_bands']==6).sum()),N768=float(sub['cell_ticks'].mean()/768),
                 endpoint_N=float(sub['terminal_n'].mean()),reach16=int((sub['peak']>=16).sum()),
                 endpoint_le2=int((sub['terminal_n']<=2).sum()),delivered=float(sub['control'].sum()/sub['steps'].sum()),
                 core_count=int(hits.sum()),crushed=int(sub['crushed'].sum()),mean_core_J=float(sub['core_impulse'].sum()/hits.sum()) if hits.sum() else None,
                 intake=float(sub['hard'].mean()),R=float(sub['R'].mean())))
    return {'bookkeeping.csv':csvtext(result),'routes.csv':csvtext(routes)}
if __name__=='__main__':
    for name,data in parts(unpack(plans(),(SCORE/'outcomes.bin').read_bytes())).items():
        with (SCORE/name).open('x') as f:f.write(data)

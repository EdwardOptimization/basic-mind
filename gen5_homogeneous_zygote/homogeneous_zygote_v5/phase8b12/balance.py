"""Post-hoc ledger identities. No new seeds, interventions or significance tests."""
import sys, json
import numpy as np
from protocol import OUT, REPORT, split
from pin import dump

def compute(write=False):
    ledger=split(np.memmap(OUT/'ledger.bin',REPORT,'r'))
    data={}
    for panel in ('solo','pvp'):
        a=ledger[panel][0]
        sub=a[a['alive']>0]
        def halves(key):
            first=int(sub['first_'+key].sum())
            return [first,int(sub[key].sum())-first]
        acid,film,shell,pressure=map(halves,['acid','sour','hard','cracks'])
        def breakdown(counts,exposures):
            # Exact midpoint product identity. Aggregate event ratios are not
            # probabilities. No assumption that two episodes refer to one object.
            v=[a/b for a,b in zip(counts,exposures)]
            exposure=(exposures[1]-exposures[0])*(v[1]+v[0])/2
            ratio=(v[1]-v[0])*(exposures[1]+exposures[0])/2
            assert abs(exposure+ratio-counts[1]+counts[0])<1e-8
            return dict(counts=counts,exposure=exposures,ratios=v,exposure_term=exposure,ratio_term=ratio)
        data[panel]=dict(survivors=len(sub),shell_by_crack_tick=breakdown(shell,pressure),
                         acid_by_sour_count=breakdown(acid,film),
                         failed_avoidance=int(np.sum(2*sub['first_acid']<sub['acid'])),
                         net_change=(shell[1]-shell[0]-acid[1]+acid[0])*12000/384/len(a))
    for panel in ('medium','high'):
        z=ledger[panel][4:6]
        pos=z['R']>0
        terms={'shell':12000*z['hard'],'acid':-12000*z['acid'],'film':380*z['sweet']-550*z['sour'],
            'soft':z['soft_heat'],'burn':-z['scald'],'impact':-z['hurt'],'maintenance_and_synthesis':-z['rent'],
            'motor':-z['motor'],'metabolic':-51*z['steps']}
        assert np.array_equal(sum(terms.values())*pos,z['R'])
        delta=lambda y:float(y[1].mean()-y[0].mean())
        econ={k:delta(v*pos) for k,v in terms.items()}
        common=pos.all(axis=0)
        assert abs(sum(econ.values())-delta(z['R']))<1e-6
        entries=int((pos[1]&~pos[0]).sum());exits=int((pos[0]&~pos[1]).sum())
        h=dict(change=delta(z['R']),both_positive=int(common.sum()),both_contribution=delta(z['R']*common),
               entrants=entries,exits=exits,new_contribution=float((z['R'][1]*~pos[0]).mean()),
               lost_contribution=-float((z['R'][0]*~pos[1]).mean()),positive_part_components=econ,
               rent_delta_all=delta(z['rent']),hard_delta_all=delta(z['hard']),acid_delta_all=delta(z['acid']))
        assert h['change']==h['both_contribution']+h['new_contribution']+h['lost_contribution']
        data[panel]=h
    target=OUT/'balance.json'
    if write:dump(target,data,True)
    assert json.loads(target.read_bytes())==data
    return data
if __name__=='__main__':print(compute('--write' in sys.argv))

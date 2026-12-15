"""Collapse only preregistered rows, with the expanded counterexamples beside them."""
from protocol import *
def extract():
    d=json.loads((OUT/'tests.json').read_text())
    by={r['name']:r['pass'] for r in d}
    groups={
        'live_sensing':[p+'/R/'+a for p in ('solo','pvp') for a in ACTIONS[1:3]],
        'mobile_tracking':['tracking/positive','tracking/zero','tracking/live'],
        'multicell':[p+'/R/'+a for p in ('solo','pvp') for a in ACTIONS[3:7]],
        'plasticity_and_random':[p+'/R/'+a for p in ('solo','pvp') for a in ACTIONS[7:9]],
        'in_life':[p+'/'+a for p in ('solo','pvp') for a in ('net_late_minus_early','net_difference_in_differences')],
        'capacity':[p+'/'+a for p in ('low','medium','high') for a in ('capacity_R','capacity_net_change')]}
    assert set(sum(groups.values(),[]))==set(by) and len(sum(groups.values(),[]))==29
    counter=json.loads((OUT/'counterexamples.json').read_text())
    return dict(holm_passed=sum(by.values()),family=len(by),
      by_question={k:dict(passed=sum(by[i] for i in items),total=len(items),members=items) for k,items in groups.items()},
      physical_probes=json.loads((OUT/'fixtures.json').read_text())['gates'],
      expanded_blind_strict_zero=not any(counter[i]['positive'] for i in ('sweep576','flux768')),
      encoding=dict(dna_bytes=80,dna_scalars=80,alloc_bytes=7464,alloc_scalars=3726,
                  active_champion_bytes=188,active_champion_scalars=88),
      retained_experiment="Natural-B",multi_scale_selection=False)
def verify(save=False):
    if save:dump(OUT/'verdict.json',extract(),True)
    assert extract()==json.loads((OUT/'verdict.json').read_text())
if __name__=='__main__':verify('--write' in sys.argv)

"""Independent consistency tests on the locked primary and calibration tables.
This script never calls the world or changes a pre-registered test.
"""
import csv,json,sys
import numpy as np
from protocol import OUT,SEL,REPORT,split,panels,ACTIONS
def audit(write=False):
    with (OUT/'finalists.csv').open() as f:
        rows=[z for z in csv.DictReader(f) if z['arm']=='Natural-B']
    with (OUT/'selection_samples.csv').open() as f:
        samples=[z for z in csv.DictReader(f) if z['arm']=='Natural-B']
    inputs=split(np.memmap(OUT/'ledger.bin',REPORT,'r'))
    gene=np.fromfile(SEL/'DNA_B.bin','i1').tolist()
    learned=dict()
    for group,table in [('canary', samples),('final',rows),('winner',[q for q in rows if int(q['chosen'])])]:
        if group=='canary':
            amount=[sum(int(q['sum_R']) for q in table if int(q['mode'])==j) for j in range(4)]
        else:
            amount=[sum(int(q[k]) for q in table) for k in ('sparse','shallow','medium','high')]
            assert sum(amount)==sum(int(q['total']) for q in table)
        learned[group]=dict(income=amount,total=sum(amount),shallow_share=amount[1]/sum(amount))
    v={'income':learned,'finalists_with_reef_profit':sum(int(q['reef_profit'])>0 for q in rows),
       'g14':gene[14],'plastic_multiplier':128+gene[14],'growth_level_weight':gene[52],
       'upper_thrust_norm':min(416,352+gene[6])}
    for tag in ('solo','pvp'):
        a=inputs[tag]
        assert a.shape==(27,512)
        b=a[0]
        assert np.all(b['full_muscle_ticks']==b['steps'])
        assert np.all(a[16]['graph_three']==0)
        assert np.all(a[3]['graph_three']==0)
        assert np.all(a[4]['graph_three']==0)
        assert np.all(b['graph_steps']==(b['steps']+7)//8)
        assert np.array_equal(a[0]['R'],a[13]['R'])
        assert np.all(a[5]['signals']==b['signals']-b['suffix_signal'])
        for j in (0,3,4,5,6,7,16):
            z=a[j]
            assert np.all(z['rent']==z['assembly']+(14*z['cell_ticks']+8*z['wire_ticks']+6*z['external_ticks'])//256)
            assert np.all(z['assembly']==240*z['births']-120*z['reclaimed']+z['formed']+2*z['formed_external'])
        if v['plastic_multiplier']==0:
            for k in ['last_w0','last_w1','last_w2','graph_reversals','graph_sufficient']:
                assert not b[k].any()
        t=b['first_rupture']
        earlier=(b['first_sour_at']>0)&(b['first_sour_at']<t)
        d=b['R'].mean()-a[18]['R'].mean()
        span=a[19]['R'].mean()-a[18]['R'].mean()
        v[tag]=dict(learning_fraction=float(d/span) if span>0 else None,
              first_acid_median=float(np.median(t[t>0])),first_acid_count=int(sum(t>0)),
              taste_before_first_rupture=int(earlier.sum()),
              taste_same_tick=int(sum((t>0)&(b['first_sour_at']==t))),
              no_prior_taste=int(sum((t>0)&(b['first_sour_at']==0)) + sum((t>0)&(b['first_sour_at']>t))),
              mean_terminal_gain=int(b['R'].sum())/len(b),mean_actuation=float(b['actuated'].sum()/b['steps'].sum()),
              profit_rows=[dict(seed=panels()[tag][0]+int(idx),
                         **{k:int(b[idx][k]) for k in ('initial_sheet','hotwire','energy','hard','acid','sweet','sour','hurt','scald','rent','motor','R')})
                         for idx in np.flatnonzero(b['R'])],
              physical_changes={ACTIONS[j]:int(sum(a[j]['physical']!=b['physical'])) for j in range(len(a))})
    buf=(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    out=OUT/'crosscheck.json'
    if write:
        with out.open('xb') as f:f.write(buf)
    assert buf==out.read_bytes()
    print('Independent wiring, receipt, allocation and rent recomposition OK')
if __name__=='__main__':audit('--write' in sys.argv)

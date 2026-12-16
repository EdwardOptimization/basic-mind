"""Post hoc attribution. Uses only the one frozen tape, adds no contrasts to Holm."""
from pathlib import Path
import numpy as np
from design import ACTIONS, group, bins, load
from protocol import OUT, BASE, authorized
from stats import ratio, csvtext

def ledger(y):
    results=[];windows=[]
    for place in ('solo','pvp'):
        for i in (3,4,5,29):
            control=group(y,place,i)
            b=group(y,place)[:len(control)]
            assert np.array_equal(b['stamp'],control['stamp'])
            if i==5:
                for key in ('anchor0','anchor1','first_paid','first_hard','first_acid','first_broken','first_e','first_rent'):
                    assert np.array_equal(b[key],control[key])
            for w in (0,3,4):
                take=(b['history']==w) if w else np.ones(len(b),bool)
                a,z=b[take],control[take]
                tag=dict(arena=place,other=ACTIONS[i],stratum='both' if not w else f'W{w}',n=len(a))
                d=a['R']-z['R']
                def yes(x):return int(x.sum())
                money=a['calories']*a['hard']-z['calories']*z['hard']
                def diff(key):return int(a[key].sum()-z[key].sum())
                av=diff('paid')-int(money.sum())
                wins=a['R']>0;ref=z['R']>0
                r=dict(**tag,full_R=float(a['R'].mean()),other_R=float(z['R'].mean()),
                       delta_R=float(d.mean()),median_gap=float(np.median(d)),
                       sd_gap=float(d.std(ddof=1)),full_only=yes(wins&~ref),other_only=yes(~wins&ref),
                       both_profit=yes(wins&ref),neither=yes(~wins&~ref),
                       full_only_contribution=int(d[wins&~ref].sum())/len(d),
                       other_only_contribution=int(d[~wins&ref].sum())/len(d),
                       both_profit_contribution=int(d[wins&ref].sum())/len(d),
                       alive_advantage=diff('alive'),full_meals=yes(a['hard']),other_meals=yes(z['hard']),
                       meals_change=diff('hard'),acid_change=diff('acid'),broken_change=diff('broken'),
                       delta_nominal_core=float(money.mean()),delta_other_receipts=av/len(d),
                       saved_toxin=-diff('toxic_cost')/len(d),saved_tax=-diff('rent')/len(d),
                       residual_after_income_toxin_tax=(int(d.sum())-diff('paid')+diff('toxic_cost')+diff('rent'))/len(d))
                assert abs(sum(r[k] for k in r if k.endswith('_contribution'))-r['delta_R'])<1.e-6
                assert r['n']==r['full_only']+r['other_only']+r['both_profit']+r['neither']
                # Nominal value is standardized by core size. Partial leaks and sharing
                # between individuals stay in the receipts residual.
                assert abs(r['delta_R']-sum(r[k] for k in ('delta_nominal_core','delta_other_receipts','saved_toxin','saved_tax','residual_after_income_toxin_tax')))<1.e-6
                results.append(r)
                counts=[]
                for label,x in [('full',a),('other',z)]:
                    seq={}
                    for prefix,k in [('seg_h','hard'),('seg_a','acid'),('seg_b','broken')]:
                        accum=np.stack([x[prefix+(str(j) if j else '')] for j in range(8)])
                        inc=np.diff(np.maximum.accumulate(accum,axis=0),prepend=0,axis=0)
                        assert np.array_equal(inc.sum(0),x[k])
                        seq[label+'_'+k]=inc.sum(1)
                    counts.append(seq)
                for j in range(8):
                    row={k:int(arr[j]) for seq in counts for k,arr in seq.items()}
                    if i==5 and j<4:assert all(row['full_'+x]==row['other_'+x] for x in ('hard','acid','broken'))
                    windows.append(dict(**tag,end_tick=(j+1)*96,**row))
    return {'spectral_accounting.csv':csvtext(results),'spectral_windows.csv':csvtext(windows)}

if __name__=='__main__':
    y=load((OUT/'worlds.i64').read_bytes(),bins(authorized(),BASE))
    data=ledger(y)
    for k,v in data.items():
        with (OUT/'score'/k).open('x') as stream:stream.write(v)

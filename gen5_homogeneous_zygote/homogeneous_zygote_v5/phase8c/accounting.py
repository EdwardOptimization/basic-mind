"""Descriptive terminal ledger decomposition. Never executes a new trial or changes a test.
The price exercise holds trajectories (including death) fixed. It is not a new world.
"""
import numpy as np
from design import layout, load, CAPS
from protocol import authorized, BASE
from pin import OUT
from stats import csvtext
from inference import C, DEN

def entries(x):
    assert np.array_equal(x['rent'],x['expend'])
    assert np.array_equal(x['R'],np.maximum(x['energy']-41000,0))
    items=dict(shell=x['hard']*x['calories'],particles=x['soft']*4630,
               coat=380*x['taste']-550*x['sour'],rupture=-12000*x['acid'],
               respiration=-51*x['steps'],muscle=-x['motor'],tissue=-x['rent'],injury=-x['hurt'])
    rem=x['energy']-41000-sum(items.values())
    # Only living subjects have a fully observed debit (no absorption at zero).
    assert np.all((rem>=-1500*x['acid']) & ((rem<=0)|(x['alive']==0)))
    items['burn_and_absorption']=rem
    items['floor']=np.maximum(41000-x['energy'],0)
    assert np.array_equal(sum(items.values()),x['R'])
    return items

def report(y):
    rows=[];sensitivity=[]
    for tag in 'BA':
        for w in range(5):
            data=y[tag][w]
            ledger=entries(data)
            for j,cap in enumerate(CAPS[1:]):
                dr=data['R'][j+1]-data['R'][j]
                rows.append(dict(arm=tag,world=w,low=CAPS[j],high=cap,delta_R=dr.mean(),
                                 **{k:(a[j+1]-a[j]).mean() for k,a in ledger.items()}))
            for price in (0,6900,12000,16800):
                # The existing ledger is repriced only for surviving bodies.
                score=np.maximum(data['energy']-41000+((price-data['calories'])*data['hard'] if price else 0),0)*data['alive']
                slope=C@score/DEN
                sensitivity.append(dict(arm=tag,world=w,price=price or 'actual',mean_slope=float(slope.mean()),
                           **{f'cap{cap}':v for cap,v in zip(CAPS,score.mean(1))}))
    return {'terminal_balance.csv':csvtext(rows),'price_sensitivity.csv':csvtext(sensitivity)}

def run(write=False):
    plans=layout(authorized(),BASE)
    metrics=report(load((OUT/'worlds.i64').read_bytes(),plans))
    for name,text in metrics.items():
        file=OUT/name
        if write:
            with file.open('x') as f:f.write(text)
        assert file.read_text()==text
if __name__=='__main__':run(True)

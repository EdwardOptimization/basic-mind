"""Separate the frequency of reaching a capacity from the gain conditional on reaching it.
Descriptive decomposition on the existing ledger only, no new worlds or selection.
"""
from design import deep,layout,load
from protocol import authorized,BASE
from pin import OUT
from stats import csvtext
import numpy as np

def decomposition(y):
    rows=[]
    for arm in ('B','A'):
        for w in (3,4):
            common=deep(y,arm,w)
            core=y[arm][w]
            for lo,hi,x,z in ((16,64,common[0],common[1]), (64,256,common[1],common[2]),
                              (64,128,core[3],core[4]),(128,256,core[4],core[5])):
                hits=x['peak']==lo
                assert x[~hits].tobytes()==z[~hits].tobytes()
                assert np.array_equal(hits,z['peak']>=lo)
                dr=z['R']-x['R'];dh=z['hard']-x['hard'];dk=z['acid']-x['acid']
                def cond(v):
                    return float(v[hits].mean()) if hits.any() else None
                rows.append(dict(arm=arm,mode=w,low=lo,high=hi,n=len(x),hit=int(hits.sum()),
                                 grew_beyond=int(sum(z['peak']>lo)),first_hit=cond(x['age_to_growth']),
                                 hit_fraction=float(hits.mean()),R_all=float(dr.mean()),R_given_hit=cond(dr),
                                 hard_all=float(dh.mean()),hard_given_hit=cond(dh),
                                 acid_all=float(dk.mean()),acid_given_hit=cond(dk),
                                 net_rent_change=cond(z['rent']-x['rent']),wins=int(sum(dr>0)),
                                 ties=int(sum(dr==0)),losses=int(sum(dr<0)),
                                 death_to_alive=int(sum(z['alive']>x['alive'])),
                                 alive_to_death=int(sum(z['alive']<x['alive']))))
    return csvtext(rows)
def run(write=False):
    world=load((OUT/'worlds.i64').read_bytes(),layout(authorized(),BASE))
    text=decomposition(world)
    target=OUT/'capacity_reach.csv'
    if write:
        with target.open('x') as f:f.write(text)
    assert target.read_text()==text
if __name__=='__main__':run(True)

"""Event-linked flux counterfactual, diagnostic only. No optimization or new worlds."""
import json,sys
import numpy as np
from protocol import OUT,REPORT,split
def ratio(x,y):
    return x/y if y else None
def audit(write=False):
    data=split(np.memmap(OUT/'ledger.bin',REPORT,mode='r'))
    out={}
    for tag in ('solo','pvp'):
        v=data[tag][0]
        assert np.all(v['warning_delta']==v['warning_omit']-v['warning_after'])
        for x,y in [('count','action'),('action','in'),('action','out'),('action','changed'),
                    ('in','reversed'),('out','reversed'),('peak_covered','triplet'),
                    ('triplet','contrast_measured'),('contrast_measured','high_contrast'),
                    ('count','observed_four'),('observed_four','rupture_four')]:
            assert (v['warning_'+x]>=v['warning_'+y]).all(),(x,y)
        assert (v['sour']>=v['warning_count']).all()
        def extract(x):
            z={k[8:]:int(x[k].sum()) for k in x.dtype.names if k.startswith('warning_')}
            return dict(lives=len(x),sour=int(x['sour'].sum()),**z,
                inward_actual=ratio(z['after'],z['action']),inward_without=ratio(z['omit'],z['action']),
                mean_relief=ratio(z['delta'],z['action']),reversal_rate=ratio(z['reversed'],z['in']),
                rupture_rate=ratio(z['rupture_four'],z['observed_four']),
                eligible_ratio=ratio(z['trace_peak'],z['trace_tail']),
                contrast_fraction=ratio(z['high_contrast'],z['contrast_measured']))
        out[tag]=dict(all=extract(v),divided=extract(v[v['births']>0]),
                      profitable=extract(v[v['R']>0]),single=extract(v[v['births']==0]))
    buf=(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    dest=OUT/'warning.json'
    if write:
        with dest.open('xb') as f:f.write(buf)
    assert buf==dest.read_bytes()
if __name__=='__main__':audit('--write' in sys.argv)

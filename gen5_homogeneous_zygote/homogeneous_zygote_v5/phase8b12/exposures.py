"""Post-opening identities on the fixed ledger. No new simulation or hypothesis."""
import sys,json
import numpy as np
from protocol import REPORT,OUT,split
from pin import dump

def check(save=False):
    panels=split(np.memmap(OUT/'ledger.bin',REPORT,'r'))
    a={}
    for name in ('solo','pvp'):
        z=panels[name][0]
        counts={}
        for cohort,sub in [('all',z),('survived',z[z['alive']>0]),('died',z[z['alive']==0])]:
            counts[cohort]={'n':int(len(sub))}
            for k in ['hard','acid','steps','hurt','sweet','sour','scald','cracks','fast','fresh','speed_only']:
                first=int(sub['first_'+k].sum())
                counts[cohort][k]=[first,int(sub[k].sum())-first]
            periods=counts[cohort]
            periods['shell_minus_acid']=[p-q for p,q in zip(periods['hard'],periods['acid'])]
            periods['net_per_384']=[v*12000/(384*len(sub)) if len(sub) else None for v in periods['shell_minus_acid']]
            periods['net_per_live_tick']=[v*12000/t if t else None for v,t in zip(periods['shell_minus_acid'],periods['steps'])]
        counts['first_complete_cones']=np.quantile(z['first_spectrum_time'],[0,.5,.95,1]).tolist()
        a[name]=counts
    for k in ['sparse','medium','high','low']:
        r=panels[k]
        z=r[5]
        live=z['cell_ticks']/z['steps']
        drag=live*(768-z['steps'])/768
        all_n=z['cell_ticks']/768
        assert np.allclose(live-drag,all_n,rtol=0,atol=2e-14)
        a[k]=dict(live_N=float(live.mean()),inactive_loss=float(drag.mean()),all_N=float(all_n.mean()),
            mean_steps=float(z['steps'].mean()),max_N=int(z['peak'].max()),at16=int(sum(z['peak']>=16)),
            cap16_32_same_trajectory=int((r[4]['final']==z['final']).sum()),
            survivors=int(z['alive'].sum()),n=int(len(z)))
    d=a['high']['live_N']-a['sparse']['live_N']
    c=a['high']['inactive_loss']-a['sparse']['inactive_loss']
    a['identity']=dict(live_difference=d,death_exposure_difference=c,all_difference=d-c)
    assert abs(d-c-(a['high']['all_N']-a['sparse']['all_N']))<2e-14
    f=OUT/'exposure.json'
    if save:dump(f,a,True)
    assert json.loads(f.read_bytes())==a
    print('Lifetime and maturity accounting',a['identity'])

if __name__=='__main__':check('--write' in sys.argv)

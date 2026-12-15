"""Post-registration accounting of observed trajectories only. No new world or new p-value."""
from protocol import *
from stats import csv_bytes
def mix(x):
    x&=0xffffffff
    x^=x>>16
    x=(x*0x7feb352d)&0xffffffff
    x^=x>>15
    x=(x*0x846ca68b)&0xffffffff
    return x^(x>>16)
def first(seed,seat):
    k=mix(seed^0x8e4932aa)
    k=mix(k+seat*123457)
    return mix(mix(k)+5*0x9e3779b9)%24
def audit(save=False):
    data=split(np.fromfile(OUT/'ledger.bin',REPORT))
    table=[];cohorts={};descriptive={}
    for lab in ['solo','pvp']:
        v=data[lab]
        base=panels()[lab][0]
        birth=np.array([first(base+i,i%panels()[lab][3]) for i in range(len(v[0]))])
        assert np.array_equal(birth,v[0]["initial_sheet"])
        w=birth//4
        tags={'shell':w==v[0]['hotwire'],'toxin':(w<3)&(w!=v[0]['hotwire']),'non_optical':w>=3}
        assert sum(s.sum() for s in tags.values())==512
        for arm in [0,3,4,5,6,7,10,11,12,14,16,17]:
            a=v[arm]
            for label,mask in tags.items():
                b=a[mask]
                table.append(dict(panel=lab,arm=ACTIONS[arm],first_receptor=label,n=len(b),positive=int(sum(b['R']>0)),R=b['R'].mean(),sum_R=int(b['R'].sum()),
                     divided=int(sum(b['births']>0)),live=int(b['alive'].sum()),armed=int(sum(b['signals']>0)),mean_peak=b['peak'].mean(),
                     opened=int(b['hard'].sum()),acid=int(b['acid'].sum())))
        a=v[0];cohorts[lab]={}
        for name,mask in [('all',a['steps']>=1),('positive',a['R']>0),('zero',a['R']==0),('dead',a['alive']==0),('alive',a['alive']==1),
                          ('no_internal_after_192',a['suffix_signal']==0),('any_internal_after_192',a['suffix_signal']>0),
                          ('has_rupture',a['acid']>0),('exposed_both_risks', (a['sour']>0)&(a['sweet']>0))]:
            b=a[mask]
            if not len(b):continue
            cohorts[lab][name]=dict(n=len(b),positive=int(sum(b['R']>0)),sum_R=int(b['R'].sum()),
                end_R=float(b['R'].mean()),mean_N=float(np.mean(b['cell_ticks']/b['steps'])),mean_live_edges=float(np.mean(b['wire_ticks']/b['steps'])),
                peak=float(np.mean(b['peak'])),first_shell=int(sum(mask&tags['shell'])),opened=int(b['hard'].sum()),
                no_wire_equal=int(sum(a['physical'][mask]==v[5]['physical'][mask])),no_wire_B=int(v[5]['R'][mask].sum()),
                n_ever_coverage=int(sum(b['coverage_ticks']>0)),ever_divided=int(sum(b['births']>0)),peak_ge8=int(sum(b['peak']>=8)),
                internal_active=int(sum(b['signals']>0)),mean_end_N=float(b['count'].mean()),mean_energy=float(b['energy'].mean()))
        descriptive[lab]=dict()
        for j in [0,7,12]:
            a=v[j]; z=a[a['alive']>0]
            descriptive[lab][ACTIONS[j]]={'survivors':len(z),'same_survivor_preference':[float(z['probe'+str(q)].mean()/16) if len(z) else None for q in range(5)]}
    caps={}
    for panel in ('sparse','low','medium','high'):
        a=data[panel];b=a[5]
        caps[panel]={'peak_max':int(b['peak'].max()),'identical_16_32':int(sum(a['final'][4]==a['final'][5])),
                     'per_birth_time_average':float(np.mean(b['cell_ticks']/b['steps'])),'active_tick_average':float(b['cell_ticks'].sum()/b['steps'].sum())}
    report=dict(root_conditioned=cohorts,probes=descriptive,capacity=caps)
    for fname,buf in [('birth_receptor.csv',csv_bytes(table)),('diagnosis.json',(json.dumps(report,sort_keys=True,indent=2)+'\n').encode())]:
        f=OUT/fname
        if save:
            with f.open('xb') as h:h.write(buf)
        assert f.read_bytes()==buf
if __name__=='__main__':audit('--write' in sys.argv)

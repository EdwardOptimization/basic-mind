"""The sole 29-test confirmatory family. All resampling uses entire paired worlds."""
from protocol import *
import csv, io
def material(v):
    a=v['first_hard']*55250-v['first_acid']*8500
    b=v['hard']*55250-v['acid']*8500-a
    return a/384,b/384,(b-a)/384
def comparisons(data):
    for panel in ('solo','pvp'):
        v=data[panel]
        for j in range(1,9):
            yield panel+'/R/'+ACTIONS[j],v['R'][0]-v['R'][j]
        a,b,d=material(v)
        yield panel+'/net_late_minus_early',d[0]
        yield panel+'/net_difference_in_differences',d[0]-d[7]
    v=data['orbit'];score=v['tracking']/(576*1024)
    yield 'tracking/positive',score[0]
    yield 'tracking/zero',score[0]-score[1]
    yield 'tracking/live',score[0]-score[2]
    contrast=np.array([-2,-1,0,1,2])[:,None]
    for panel in ('low','medium','high'):
        v=data[panel]
        yield panel+'/capacity_R',(v['R']*contrast).sum(0)/10
        yield panel+'/capacity_net_change',(material(v)[-1]*contrast).sum(0)/10
def paired(idx,name,v):
    rng=np.random.default_rng(441249+idx)
    v=v.astype(np.float64);d=v[v!=0];n=len(d)
    delta=v.sum();tol=max(1e-12,abs(delta)*1e-12)
    if n<=16:
        signs=np.arange(1<<n)[:,None]>>np.arange(n)[None,:]&1
        p=float(np.mean(((signs*2-1)*d).sum(1)>=delta-tol))
    else:
        hits=0
        for _ in range(100):
            block=2*rng.integers(2,size=(2000,n),dtype='i1')-1
            hits+=int(np.sum((block*d).sum(1)>=delta-tol))
        p=(hits+1)/200001
    if n:
        bt=np.concatenate([v[rng.integers(len(v),size=(1000,len(v)))].mean(1) for j in range(20)])
        lb,ub=np.quantile(bt,[.025,.975]).tolist()
    else:lb=ub=0.
    return dict(name=name,n=len(v),mean=float(v.mean()),lo=lb,hi=ub,win=int(sum(v>0)),
                loss=int(sum(v<0)),tie=len(v)-n,p=p,flips=200000 if n>16 else 1<<n)
def family(data):
    tests=[paired(i,k,v) for i,(k,v) in enumerate(comparisons(data))]
    assert len(tests)==29
    highest=0.
    for i,r in enumerate(sorted(tests,key=lambda t:t['p'])):
        highest=min(1.,max(highest,(len(tests)-i)*r['p']))
        r['holm']=highest;r['pass']=highest<=.05 and r['mean']>0
    return tests
def quantile(hist):
    skip=int(hist[:1].sum())
    v=hist[1:255][::-1].cumsum()
    if not v[-1]:return dict(n=0)
    index=254-np.searchsorted(v,[.1*v[-1],.5*v[-1],.9*v[-1]])
    return dict(n=int(v[-1]),p10_p50_p90=(np.log(.5)/np.log1p(-index/256)).tolist(),not_yet_updated=skip)
def div(a,b):
    return float(a/b) if b else None
def summary(r):
    m={k:float(r[k].mean()) for k in KEYS}
    early,late,change=material(r)
    m.update(n=len(r),denominator=384,net_first=float(early.mean()),net_second=float(late.mean()),late_minus_early=float(change.mean()),
             encounter_eff_early=div(m['first_hard'],m['first_encounters']),
             encounter_eff_late=div(m['hard']-m['first_hard'],m['hard_encounters']-m['first_encounters']),
             burst_eff_early=div(m['first_hard'],m['first_hard']+m['first_burst']),
             burst_eff_late=div(m['hard']-m['first_hard'],m['hard']-m['first_hard']+m['burst']-m['first_burst']),
             shell_preference_early=div(m['early_spectral_response'],m['early_views']*2048),
             shell_preference_late=div(m['late_spectral_response'],m['late_views']*2048),
             weight_order=float(np.mean(r['last_w1']>r['last_w2'])),
             weight_tied=float(np.mean(r['last_w1']==r['last_w2'])),
             r_positive=float(np.mean(r['R']>0)),per_life_divided=int(sum(r['births']>0)),
             mean_cells=m['cell_ticks']/m['steps'],mean_links=m['wire_ticks']/m['steps'],
             active_bundles=(m['wire_ticks']+m['cell_ticks']*9)/m['steps'],
             entropy_bits=m['readout_entropy_q20']/1048576,
             pursuit=m['tracking']/(576*1024),projection_right=div(m['right'],m['nright']*1024),
             projection_left=div(m['left'],m['nleft']*1024),
             pursuit_alignment=div(m['aligned'],m['ntrack']),instant_mirror=div(m['command_cross'],m['mirror_count']*2048),
             bytes_ratio=m['body_bytes']/80,scalar_ratio=m['scalar_count']/80,
             tau_all=quantile(r['rates'].sum(0)),tau_late=quantile(r['mature'].sum(0)),tau_cell=quantile(r['cells'].sum(0)),
             mass_by_rate=r['mature'].sum(0).tolist(),cell_mass_by_rate=r['cells'].sum(0).tolist())
    rows=[]
    for i,v in enumerate(np.moveaxis(r['timeline'],1,0)):
        n=int(v[:,0].sum())
        rows.append(dict(t=i*48,alive=n,stock=float(v[:,3].mean()),cells=div(v[:,1].sum(),n),
                         links=div(v[:,2].sum(),n),soft=float(v[:,4].mean()),hard=float(v[:,5].mean())))
    m['timeline']=rows
    return m
def csv_bytes(rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return buf.getvalue().encode()
def report(data):
    all_results={};table=[]
    for label,(_,_,_,_,arms) in panels().items():
        all_results[label]={}
        for j,(arm,cap) in enumerate(arms):
            name=ACTIONS[arm] if label in ('solo','pvp','orbit') else str(cap)
            m=summary(data[label][j])
            all_results[label][name]=m
            table.append(dict(panel=label,arm=name,**{k:v for k,v in m.items() if type(v) not in (list,dict)}))
    return all_results,table
def audit_stats(save=False):
    raw=np.fromfile(OUT/'ledger.bin',REPORT)
    data=split(raw);tests=family(data);details,table=report(data)
    for k,obj in [('tests.json',tests),('summary.json',details)]:
        if save:dump(OUT/k,obj,True)
        assert json.loads((OUT/k).read_text())==obj
    for k,records in [('holm.csv',tests),('summary.csv',table)]:
        b=csv_bytes(records)
        if save:
            with (OUT/k).open('xb') as f:f.write(b)
        assert b==(OUT/k).read_bytes()
    print('Holm',sum(r['pass'] for r in tests),len(tests))
    return tests,details
if __name__=='__main__':audit_stats('--write' in sys.argv)

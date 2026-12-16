"""Post-score accountability. Read-only bookkeeping and disjoint diagnostic streams."""
import csv, math,io
from stats import *
from pin import OUT
def analysis(y):
    paired=[]
    for a in MAIN:
        for m in [3,4]:
            panel=y[a+f'.T{m}'];ref=panel[3]
            for j in range(4,7):
                b=panel[j]
                delta=lambda k:float((b[k]-ref[k]).mean())
                assert np.all(b['alive']) and np.all(ref['alive']) 
                assert abs(delta('energy')-(delta('uptake')-delta('motor')-delta('rent')-delta('hurt')))<1e-8
                paired.append(dict(arm=a,mode=m,cap=CAPS[j],n=len(b),R16=float(ref['R'].mean()),
                  R=float(b['R'].mean()),dR=delta('R'),dE=delta('energy'),dClip=delta('R')-delta('energy'),dU=delta('uptake'),dRent=delta('rent'),
                  dMotor=delta('motor'),dBruise=delta('hurt'),share_rent=ratio(-delta('rent'),delta('R')),
                  static_same_bill_difference=float((np.maximum(0,b['energy']-41000+b['rent']-ref['rent'])-ref['R']).mean()),
                  changed_min=int(b['changed_edges'].sum()),nonzero_frac=ratio(b['trained_edges'].sum(),(b['quiet_edges']+b['trained_edges']).sum()),
                  chemical_paths=int(b['active_path'].sum()),geometric_paths=int(b['reaches'].sum()),
                  structural_interneurons=int(b['hidden'].sum()),incident_edges=int((b['trained_edges']+b['quiet_edges']).sum()),
                  nonzero_edges=int(b['trained_edges'].sum()),silent_delta=float((b['R']-y[f'{a}.Silent.T{m}'][j-4]['R']).mean()),
                  passive_fraction_of_R16=ratio(y[f'Drift.T{m}'][:,0].mean(),ref['R'].mean())))
    return paired
def mechanism(path):
    data=[{k:int(v) for k,v in x.items()} for x in csv.DictReader(io.StringIO(path))]
    dev={}
    for i,arm in enumerate(MAIN):
        for cap in (16,1024):
            subset=[q for q in data if q['cap']==cap and q['dna']==i and q['env']>0]
            assert len(subset)==2
            s={k:sum(q[k] for q in subset) for k in subset[0]}
            keys='lives live cell_ticks internal internal_edges nonzero weighted_exit any_rem any_elig chemical contact_updates nonzero_ac nonzero_s excited tries ca_change gap_changes actuations divergence_noValue divergence_silent'.split()
            dev[f'{arm}.{cap}']={k:s[k] for k in keys}|dict(motor_debit=s['motor']/s['lives'],subtick_motor_bill=s['micro_work']/1e6/s['lives'])
        q=next(r for r in data if r['cap']==1024 and r['dna']==i and r['env']==0)
        dev[arm+'.T0']=dict(worlds=q['lives'],mean_N=q['cell_ticks']/768/q['lives'],
                  without_background_or_geometry=q['Ndark']/768/q['lives'],dark_survived=q['aliveDark'],
                  terminal_N=q['Nend']/q['lives'],live_hidden_calcium_fraction=ratio(q['excited'],q['internal']))
    return dev
def extra(y,data):
    p=analysis(y)
    f=mechanism(data)
    q=[a for a in p if a['arm']=='Tidal']
    summary=dict(development=f,holdout={k:sum(a[k] for a in q) for k in
                 ('geometric_paths','chemical_paths','structural_interneurons','incident_edges','nonzero_edges','changed_min')},
                 nominal_scales=CAPS,
                 calibration={k:dict(axes_mean_at_60=float(y['water.'+k][0,:,13].mean()/2048),
                 n_positive=int((y['water.'+k][0,:,13]>0).sum())) for k in FAMILIES})
    history=json.loads((OUT/'history_audit.json').read_text())
    for a in p:
        h=history['economics'][str(a['mode'])]['premium']
        a['history_premium']=h
        a['premium_vs_rent']=ratio(h,a['dRent'])
    return {'accounting.csv':csvtext(p),'diagnosis.json':encode(summary)}
if __name__=='__main__':
    from benchmark import plans,unpack,SCORE
    x=unpack(plans(),(SCORE/'outcomes.bin').read_bytes())
    for k,v in extra(x,(SCORE/'mechanism.csv').read_text()).items():
        with (SCORE/k).open('x') as f:f.write(v)

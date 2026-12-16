"""Post-score accountability. Read-only bookkeeping and disjoint diagnostic streams."""
import csv, math,io
from stats import *
from pin import OUT
def units_credit():
    """Paired one-generation accounting. No re-use of fitness for evolution."""
    from pedigree import get,select
    names=['tidal_only','raw','selected']
    table=[]
    for site in range(1,5):
        z=get('cloud' if site==4 else 'local',site)
        for gen in range(64):
            e=z['energy'][gen,2]
            a,b=e.T
            scores=[a,a+b,a+25*b]
            def ranking(v):
                return np.argsort(-v,kind='stable')[:min(16,(v>0).sum())]
            chose=ranking(scores[-1])
            row=dict(site=site,gen=gen,tidal=int(a.sum()),reef=int(b.sum()),positive_reef=int((b>0).sum()),parents=len(chose))
            if gen<63:
                x=z['pop'][gen,2]
                real=select(x,scores[-1],gen,site)
                assert np.array_equal(real,z['pop'][gen+1,2])
            for k,r in zip(names[:2],scores[:2]):
                alt=ranking(r)
                row[k+'_slots']=len(set(chose)-set(alt))
                row[k+'_changed']=int(not np.array_equal(alt,chose))
                row[k+'_children']=int(np.any(real!=select(x,r,gen,site),axis=1).sum()) if gen<63 else 0
            table.append(row)
    return table

def transitions(y):
    # Post-score descriptive partition, no added hypothesis or filtering.
    rows=[]
    for name in MAIN:
        for mode in (3,4):
            panel=y[f'{name}.T{mode}']
            a=panel[3]
            for cap,b in zip(CAPS[4:],panel[4:]):
                d=b['R']-a['R']
                row=dict(arm=name,mode=mode,cap=cap,n=len(a),total=int(d.sum()))
                both=a['R']>0
                target=b['R']>0
                parts=[both&target,~both&target,both&~target,~both&~target]
                assert np.all(np.sum(parts,axis=0)==1)
                for mask,label in zip(parts,['both','gained','lost','neither']):
                    row[label]=int(mask.sum())
                    row[label+'_delta']=float(np.sum(d[mask])/len(a))
                assert sum(int(d[x].sum()) for x in parts)==int(d.sum())
                row['deaths']=int(np.sum(~b['alive'].astype(bool)))
                row['deaths_on_lost']=int(np.sum((b['alive']==0)&both))
                rows.append(row)
    return csvtext(rows)

def analysis(y):
    paired=[]
    for a in MAIN:
        for m in [3,4]:
            panel=y[a+f'.T{m}'];ref=panel[3]
            for j in range(4,7):
                b=panel[j]
                delta=lambda k:float((b[k]-ref[k]).mean())
                def overflow(t):
                    # The final debit can exceed the remaining supply. No negative
                    # energy is subsequently collectible from a dead body.
                    raw=41000+t['uptake']-t['motor']-t['rent']-t['hurt']-51*t['steps']
                    assert np.array_equal(t['energy'],np.maximum(raw,0))
                    return float(np.maximum(-raw,0).mean())
                floor_delta=overflow(b)-overflow(ref)
                residual=delta('energy')-(delta('uptake')-delta('motor')-delta('rent')-delta('hurt')-51*delta('steps')+floor_delta)
                assert abs(residual)<1.e-8
                paired.append(dict(arm=a,mode=m,cap=CAPS[j],n=len(b),R16=float(ref['R'].mean()),
                  R=float(b['R'].mean()),dR=delta('R'),dE=delta('energy'),dClip=delta('R')-delta('energy'),dU=delta('uptake'),dRent=delta('rent'),
                  residual=residual,dBase=51*delta('steps'),dFloor=floor_delta,dMotor=delta('motor'),dBruise=delta('hurt'),share_rent=ratio(-delta('rent'),delta('R')),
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
    distances=[]
    for k in MAIN:
        for t in (3,4):
            group=y[k+'.T'+str(t)]
            for cap,b in zip(CAPS,group):
                d=dict(arm=k,mode=t,cap=cap)
                for name in ['terminal_n','receptors','returning','returned_changed','pruned_total','inner_chain','active_path','peak_births','peak_cost','first_tissue','arrival_span','body_synth','decisions','conflicts','score','stable_at','learning']:
                    d[name]=float(b[name].mean())
                d.update(Silent_R=(float(b['R'].mean()-y[f'{k}.Silent.T{t}'][[64,256,1024].index(cap)]['R'].mean()) if cap>=64 else None),
                         activity=ratio(b['triggered_return'].sum(),b['dynamic_return'].sum()),
                         long_fraction=ratio(b['slow7'].sum(),b['live_gate'].sum()),
                         reverse=ratio(b['conflicts'].sum(),b['decisions'].sum()),
                         reverse_out_of_11=float(b['conflicts'].mean()/11))
                distances.append(d)
    summary['premium_check']=[dict(arm=a['arm'],mode=a['mode'],ratio=a['premium_vs_rent'],met=a['history_premium']>3.5*max(0,a['dRent'])) for a in p if a['cap']==1024]
    with (OUT/'selection'/'trajectory.csv').open() as fp: rows=list(csv.DictReader(fp))
    mix=[x for x in rows if x['arm']=='Mixed']
    summary['mixed_ledger']={}
    for t in [0,1,2]:
        draw=[x for x in mix if t==0 or (t==1 and int(x['generation'])<8) or (t==2 and int(x['generation'])>=56)]
        a,b=[sum(int(x[f]) for x in draw) for f in ['tidal_sum','reef_sum']]
        summary['mixed_ledger'][['all','first8','last8'][t]]=dict(tidal=a,reef=b,unscaled_tidal_fraction=ratio(a,a+b),tidal_fraction=ratio(a,a+25*b))
    counter=units_credit()
    summary['unit_effect']={k:sum(x[k] for x in counter) for k in counter[0] if k not in ['site','gen','tidal','reef']}
    return {'transitions.csv':transitions(y),'units_credit.csv':csvtext(counter),'sensitivity.csv':csvtext(distances),'accounting.csv' :csvtext(p),'diagnosis.json':encode(summary)}
if __name__=='__main__':
    from benchmark import plans,unpack,SCORE
    x=unpack(plans(),(SCORE/'outcomes.bin').read_bytes())
    for k,v in extra(x,(SCORE/'mechanism.csv').read_text()).items():
        with (SCORE/k).open('x') as f:f.write(v)

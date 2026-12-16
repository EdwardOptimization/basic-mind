"""Frozen paired estimator. Unit of resampling is the world, never a cell or tick."""
from design import *
from inference import test,holm,C,DEN
from pedigree import csvtext
import json
def rate(label,block,b0,h0,b1,h1):
    # Paired exchange of the two bivariate counts leaves their pooled
    # marginal invariant. Cross-multiply without changing the null.
    n0,n1=b0+h0,b1+h1
    l=int(n0.sum());r=int(n1.sum())
    v=(b0-b1)*(l+r)-(n0-n1)*int((b0+b1).sum())
    assert int(v.sum())==2*int(b0.sum()*r-b1.sum()*l)
    return test(label,block,v if l*r else v*0,len(v)/(2*max(1,l*r)))
def efficiency(x):
    return np.maximum(0,129-x['stable_at'])*x['stable']
def angles(a):
    v=a['visual'];p=a['axis']
    u=(p+np.where(p&65536,-v,v))&65535
    return np.minimum(u,65536-u),((p^v)&65536)>0
def alignment(x,k):
    value=x['cal'+str(k)];n=x['n'+str(k)]
    return np.sign(value)*((np.abs(value)*1000000)//np.maximum(1,1024*n))
def average(x):return float(np.mean(x)) if x.size else None
def ratio(x,y):return float(x/y) if y else None
def comparisons(y):
    tests=[]
    for panel in ['solo','pvp']:
        def a(i):return y[f'{panel}.{i}']
        def add(label,block,v,d=1,required=True):
            tests.append(test(panel+'/'+label,block,v,d,required))
        base=a(0)
        for group,indices in [('senses',(1,2)),('spectrum',SPECTRUM),('tissue',range(7,14)),('gentle_harvest',(16,23,25)),('delay',(17,)),('embodiment',(14,15,24))]:
            for j in indices:
                add('R/'+ACTIONS[j],group,base['R'][:len(a(j))]-a(j)['R'])
        live=base['alive'];opened=base['hard']-2*base['first_hard'];avoided=2*base['first_acid']-base['acid']
        for label,delta in [('opening',opened),('avoidance',avoided),('balance',opened+avoided)]:
            add(label,'adaptation',live*delta,1/384)
            add(label+'_all','descriptive',delta,1/384,False)
        tests.append(rate(panel+'/late_crush_rate','adaptation',live*base['first_crushed'],live*base['first_hard'],
                        live*(base['crushed']-base['first_crushed']),live*(base['hard']-base['first_hard'])))
        for j in (6,23):
            z=a(j);q=base[:len(z)]
            tests.append(rate(panel+'/crush_vs_'+ACTIONS[j],'gentle_harvest',z['crushed'],z['hard'],q['crushed'],q['hard']))
        add('datapath','delay',base['R'])
        add('long_path','delay',base['R'][base['delay_a']+base['delay_s']>=5])
        # Angular distance in the composed orthogonal map. No folding a reflection
        # into an identity rotation. Both subpopulations are tested unconditionally.
        theta,opposite=angles(base)
        net=(base['hard']-base['first_hard']-base['acid']+base['first_acid'])*base['calories']
        for tag,mask in [('large',theta*6>=65536),('reflected',opposite)]:
            add(tag+'_positive','embodiment',base['R'][mask])
            add(tag+'_vs_fixed','embodiment',(base['R']-a(6)['R'])[mask])
            add(tag+'_late','embodiment',net[mask])
            add(tag+'_alignment','embodiment',(alignment(base,1)-alignment(base,0))[mask],1e-6)
    tr=y['orbit']['tracking']
    for k,x in [('positive',tr[0]),('vs_zero',tr[0]-tr[1]),('vs_perm',tr[0]-tr[2])]:
        tests.append(test('orbit/'+k,'senses',x,1/576/1024))
    z=factors(y)
    for field in ('R','hard','acid','crushed'):
        x,b,c,d,u=[a[field] for a in z]
        sign=-1 if field in ('acid','crushed') else 1
        for name,v,f in [('E9-E8',b+d-x-c,.5),('C9-C8',c+d-x-b,.5),('interaction',d-c-b+x,1),
                         ('E9_at_C8',b-x,1),('E9_at_C9',d-c,1),('C9_at_E8',c-x,1),('C9_at_E9',d-b,1),('main_vs_U',d-u,1)]:
            tests.append(test('factor/'+field+'/'+name,'factorial',sign*v,f,field=='R' and name in ['E9-E8','C9-C8','interaction']))
    for w in ['W3','W4']:
        a=y[w];v=a[0]
        for field in ('R','hard','efficiency'):
            data=efficiency(v) if field=='efficiency' else v[field]
            tests.append(test(w+'/slope/'+field,'extrapolation',C@data,1/DEN))
            for i in (3,4,5):
                tests.append(test(f'{w}/{CAPS[i-1]}-{CAPS[i]}/'+field,'extrapolation',data[i]-data[i-1]))
        for i in (3,4,5):
            for j in (1,2,3,4):
                tests.append(test(f'{w}/{CAPS[i]}/vs_'+SCALE[j],'controls',v[i]['R']-a[j,i]['R']))
        tests.append(test(w+'/transfer_minus_inscale','reference',v[4]['R']-a[5,4]['R'],1,False))
    return holm(tests)
def factors(y):
    return [y['solo.0'] if i==3 else y[f'factor.{i}'] for i in range(5)]
def graduate(rows):
    blocks={}
    for k in ('senses','spectrum','tissue','adaptation','gentle_harvest','delay','embodiment','factorial','extrapolation','controls'):
        s=[q for q in rows if q['block']==k and q['required']]
        miss=[q['name'] for q in s if not q['pass']]
        assert s
        blocks[k]=dict(passed=len(s)-len(miss),total=len(s),all=not miss,missing=miss)
    assert blocks['spectrum']['total']==16
    ok=all(b['all'] for b in blocks.values())
    return dict(science_conjunction_2d=ok,external_authorized=ok,blocks=blocks,family=len(rows),holm_pass=sum(r['pass'] for r in rows),
        required=sum(r['required'] for r in rows),required_pass=sum(r['pass'] and r['required'] for r in rows))
def telemetry(a):
    h=a['stable']>0;n=len(a)
    return dict(worlds=n,R=average(a['R']),profitable=int((a['R']>0).sum()),alive=int(a['alive'].sum()),
      hard=average(a['hard']),acid=average(a['acid']),crushed=average(a['crushed']),
      crush_rate=ratio(a['crushed'].sum(),(a['crushed']+a['hard']).sum()),
      gross=average(a['energy']-41000),steps=average(a['steps']),encounters=average(a['encounters']),
      efficiency=average(efficiency(a)),late_open_gain=average(a['hard']-2*a['first_hard']),
      late_acid_avoided=average(2*a['first_acid']-a['acid']),late_crush_avoided=average(2*a['first_crushed']-a['crushed']),
      learned=int(h.sum()),reached_alive=int((h&(a['alive']>0)).sum()),
      contact_median_reached_only=float(np.median(a['stable_at'][h])) if h.any() else None,
      N768=average(a['cell_ticks'])/768,Nlive=ratio(a['cell_ticks'].sum(),a['steps'].sum()),peak_avg=average(a['peak']),peak=int(a['peak'].max()),
      edges=ratio(a['edge_ticks'].sum(),a['steps'].sum()),edge_peak_avg=average(a['edges_at_peak']),
      hidden_peak_avg=average(a['internal']),two_hop_fraction=ratio(a['two_plus'].sum(),a['internal'].sum()),
      disconnected_internal=ratio(a['naive_hidden'].sum(),a['internal'].sum()),hops_max=int(a['max_hops'].max()),
      dynamic_x=average(a['scalars_live'])/80,bytes_x=average(a['bytes_live'])/80,
      muscles_max=int(a['peak_units'].max()),bundles_max=int(a['high_periph'].max()),
      intake=average(a['hard']*a['calories']+a['soft']*2170+a['taste']*380),
      positive_taps=int((a['delta_updates']>0).sum()),rent=average(a['rent']),hurt=average(a['hurt']),motor=average(a['motor']))
def halves(a):
    d={}
    for name,x in [('all',a),('survivors',a[a['alive']==1])]:
        r=dict(count=len(x))
        for k in ('hard','acid','crushed','steps','hurt','sour','taste','breach'):
            first=int(x['first_'+k].sum());r[k]=[first,int(x[k if k!='breach' else 'breached'].sum())-first]
        r['intact_minus_acid']=[i-j for i,j in zip(r['hard'],r['acid'])]
        r['value_net']=[int((v*x['calories']).sum()) for v in (x['first_hard']-x['first_acid'],
                         x['hard']-x['acid']-x['first_hard']+x['first_acid'])]
        d[name]=r
    return d
def breakdown(y):
    # Read-only physical decomposition. The self never sees these fields.
    rows=[];body=[];adapt={}
    for name in ('solo','pvp'):
        for j in sorted((0,*SPECTRUM,*OTHER)):
            x=y[f'{name}.{j}']
            rows.append(dict(panel=name,arm=ACTIONS[j],**telemetry(x)))
        a=y[f'{name}.0'];rot,opp=angles(a)
        for tag,labels in [('degrees30',np.minimum(5,rot*12//65536)),('reflected',opp.astype('i8')),
                           ('large',(rot*6>=65536).astype('i8')),('delay',a['delay_s']+a['delay_a']),('mass',a['mass']),('mode',a['history'])]:
            for val in np.unique(labels):
                mask=labels==val;z=a[mask];q=y[f'{name}.6'][mask]
                curve={k:float(alignment(z,j).mean()/1e6) for j,k in enumerate(['tick_0_31','tick_32_63','tick_64_191','tick_192_767'])}
                body.append(dict(panel=name,axis=tag,value=int(val),R_fixed=average(q['R']),**curve,**telemetry(z)))
        adapt[name]=halves(a)
    return rows,body,adapt
def outputs(p,y):
    audit=verify(p,y)
    rows=comparisons(y);g=graduate(rows)
    arms,body,hist=breakdown(y)
    factors_table=[dict(arm=k,**telemetry(a)) for k,a in zip(FACTOR,factors(y))]
    caps=[];learning=[];capacity=[];ratios={};dose=[]
    for w in ('W3','W4'):
        a=y[w]
        ratios[w]=ratio(a[0,4]['R'].sum(),a[5,4]['R'].sum())
        for i,n in enumerate(SCALE):
            for j,c in enumerate(CAPS):
                z=a[i,j];key=dict(mode=w,arm=n,cap=c)
                caps.append(dict(**key,**telemetry(z)))
                hist[w+'/'+n+'/'+str(c)]=halves(z)
                for t in (6,8,12,16,24,32,48,64,96,128):
                    hit=(z['stable']==1)&(z['stable_at']<=t)
                    learning.append(dict(**key,contacts=t,n=len(z),attained=int(hit.sum()),share=average(hit),
                                         reached_budget=int((z['encounters']>=t).sum()),success_alive=int((hit&(z['alive']==1)).sum())))
                for t in range(8):
                    dose.append(dict(**key,tick=96*(t+1),mean_cells=average(z['epoch'+(str(t) if t else '')])/96))
                if not j:continue
                low=a[i,j-1]
                capacity.append(dict(**key,previous_cap=CAPS[j-1],touched=int((low['peak']==CAPS[j-1]).sum()),
                        exceeded=int((z['peak']>CAPS[j-1]).sum()),saturated=int((z['peak']==c).sum()),
                        changed_R=int((z['R']!=low['R']).sum()),delta_R=average(z['R']-low['R']),
                        delta_hard=average(z['hard']-low['hard'])))
    nozero=telemetry(y['barren'])
    tr=[float(v.mean()/576/1024) for v in y['orbit']['tracking']]
    report=dict(transfer_ratio=ratios,barren=nozero,orbit=tr,summary=audit)
    csvs=dict(tests=rows,mechanisms=arms,embodiment=body,factorial=factors_table,capacity=caps,
              learning=learning,reach=capacity,development=dose)
    objs=dict(graduation=g,adaptation=hist,summary=report,tests=rows)
    return {**{k+'.csv':csvtext(v) for k,v in csvs.items()},**{k+'.json':json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+'\n' for k,v in objs.items()}}

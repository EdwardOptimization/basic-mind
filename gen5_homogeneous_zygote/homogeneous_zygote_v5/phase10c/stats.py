"""All hypothesis tests are signed at the paired world level. One Holm family."""
import math,json
from collections import defaultdict
from design import *
from inference import test,holm,C,DEN
from pedigree import csvtext

def encode(x):
    return json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n'
def ratio(a,b):
    return float(a/b) if b else None

def report(b):
    f=('R alive steps energy uptake hard acid crushed hurt motor rent contacts early_hard early_acid early_crushed peak terminal_n '
       'terminal_edges births deaths receptors units hidden two_plus reaches active_path quiet_edges trained_edges hidden_weights changed_edges trace_edges rem_edges peak_edges '
       'learning decisions correct wrong ties score conflicts anticipate fallacy peak_force world_debit world_intake').split()
    y={k:float(b[k].mean()) for k in f}
    edges=(b['trained_edges']+b['quiet_edges']).sum()
    y.update(nonzero_share=ratio(b['trained_edges'].sum(),edges),changed_share_min=ratio(b['changed_edges'].sum(),edges),
       traced_share=ratio(b['trace_edges'].sum(),edges),fractional_share=ratio(b['rem_edges'].sum(),edges),
       n=len(b),positive=int(np.sum(b['R']>0)),profit_rate=float(np.mean(b['R']>0)),N768=float(b['cell_ticks'].mean()/768),
       Nlive=ratio(b['cell_ticks'].sum(),b['steps'].sum()),internal768=float(b['hidden_ticks'].mean()/768),
       edges768=float(b['edge_ticks'].mean()/768),N_ge2=ratio(b['two_plus'].sum(),b['hidden'].sum()),
       reaches_frac=ratio(b['reaches'].sum(),b['hidden'].sum()),learned_path_frac=ratio(b['active_path'].sum(),b['hidden'].sum()),
       initial_net=float(b['early_energy'].mean()-41000),late_net=float((b['energy']-b['early_energy']).mean()),
       initial_uptake=float(b['early_uptake'].mean()),late_uptake=float((b['uptake']-b['early_uptake']).mean()),
       peak_byte_ratio=float(b['bytes_live'].mean()/80),peak_scalar_ratio=float(b['scalars_live'].mean()/80),
       hit_rate=float((b['stable_at']>0).mean()),censored_time=float(769-y['learning']),
       correct_fraction=ratio(b['correct'].sum(),(b['correct']+b['wrong']).sum()),
       neutral_chance=float(.5+y['score']/22),contrary_fraction=ratio(b['anticipate'].sum(),(b['anticipate']+b['fallacy']).sum()),
       gradients_reversed=int(b['conflicts'].sum()),forecast_score=float(b['score'].mean()/11),
       immediate_score=float(b['sign_now'].mean()/11))
    for k in ("returning","returned_changed","inner_chain","pruned_total","arrival_span","peak_births","peak_cost","first_tissue","body_synth"):
        y[k]=float(b[k].mean())
    y.update(slow_ge_50=ratio(b['slow7'].sum(),b['live_gate'].sum()),
             slow_ge_118=ratio(b['slow3'].sum(),b['live_gate'].sum()),
             slow_ge_350=ratio(b['slow1'].sum(),b['live_gate'].sum()),
             fast_le_2=ratio(b['fast150'].sum(),b['live_gate'].sum()),
             active_ac=ratio(4*b['hidden_active'].sum(),b['live_gate'].sum()),
             return_drive=ratio(b['triggered_return'].sum(),b['dynamic_return'].sum()),
             reverse_per_chance=float(b['conflicts'].mean()/11),
             reverse_if_decided=ratio(b['conflicts'].sum(),b['decisions'].sum()))
    return y
def scales(y):
    result=[];curves=[]
    for k,b in y.items():
        if k.startswith(('water.','cross.','Drift.')):continue
        label,env=k.rsplit('.',1)
        caps=CAPS if len(b)==7 else CAPS[-3:] if len(b)==3 else [256 if label=='InScale' else 1]
        for z,cap in zip(b,caps):
            tag=dict(arm=label,env=env,cap=cap)
            r=report(z)
            r['passive_R']=float(y['Drift.'+env][:,0].mean())
            result.append(tag|r)
            for j in range(8):
                v={f:float(z[f+(str(j) if j else '')].mean()) for f in ['epN','epE','epU','epRight','epWrong']}
                curves.append(tag|dict(begin=96*j,end=96*(j+1),N=v['epN']/96,net=v['epE'],uptake=v['epU'],right=v['epRight'],wrong=v['epWrong']))
    return result,curves
def transfer(y):
    rows=[]
    for k,b in y.items():
        if k.startswith('cross.'):
            _,world,size,name=k.split('.')
            rows.append(dict(world='Tidal' if int(world) else 'Reef',players=int(size),arm=name,cap=16)|report(b[0]))
    return rows
def water(y):
    return [dict(arm=k,cut=c,worlds=len(b),positive_t60=int((b[:,13]>0).sum()),
             mean_t60=float(b[:,13].mean()/1024),reflected=int(b[:,2].sum()),
             reflected_positive=int(((b[:,13]>0)&(b[:,2]>0)).sum()),terminal_N=float(b[:,12].mean()),
             **{f'block_{j}':float(b[:,5+j].mean()/16384) for j in range(6)})
            for k in FAMILIES for c,b in zip(('intact','fixed','no_assoc','isolate'),y['water.'+k])]
def gates(y):
    t=[];hard={}
    def add(k,group,d,unit=1.,req=False):t.append(test(k,group,np.asarray(d,dtype=np.int64),unit,req))
    for dna in MAIN:
        primary=dna=='Tidal'
        for m in [3,4]:
            tag=f'{dna}.T{m}';a=y[tag]
            for f in ['R','score','learning']:
                unit=1./11 if f=='score' else 1.
                for i,j in [(3,4),(4,5),(3,6),(5,6)]:
                    add(f'{tag}/{f}/{CAPS[i]}-{CAPS[j]}',f if primary else 'Mixed',a[j][f]-a[i][f],unit,primary and (i,j)!=(5,6))
                add(f'{tag}/{f}/slope', 'slope',C@a[f], unit/DEN)
            for j,v in enumerate(a[-3:]):
                for ctrl in CONTROLS:
                    ref=y[(ctrl if ctrl=='Random' else dna+'.'+ctrl)+f'.T{m}'][j]
                    add(f'{tag}/vs_{ctrl}/{CAPS[4+j]}','internal' if primary else 'Mixed',v['R']-ref['R'],1.,primary)
            for i,c in [(0,'Unicell'),(5,'InScale')]:
                add(f'{tag}/vs_{c}','direct',a[i]['R']-y[f'{c}.T{m}'][0]['R'])
            add(tag+'/vs_passive','direct',a[3]['R']-y[f'Drift.T{m}'][:,0])
            add(tag+'/learned_vs_first','epochs',a[3]['energy']+41000-2*a[3]['early_energy'])
        barren=y[dna+'.T0'][-1]
        hard[dna]=dict(N768=float(barren['cell_ticks'].mean()/768),survival=float(barren['alive'].mean()),
                       all=bool(barren['cell_ticks'].mean()/768<6 and barren['alive'].mean()>=.95))
    for dna in FAMILIES:
        r=y['water.'+dna][:,:,13].astype('i8')
        add(dna+'/alignment','embodiment',r[0],1/1024,dna=='Tidal')
        add(dna+'/reafference','embodiment',r[0]-r[2],1/1024,dna=='Tidal')
    for m in [0,1]:
        for p in [1,4]:
            for dx,dy in [('Mixed','Tidal'),('Mixed','Reef'),('Tidal','Reef')]:
                for f in (['R'] if m else ['R','hard']):
                    tag=f'cross.{m}.{p}.'
                    add(tag+f'{dx}-{dy}/{f}','transfer',y[tag+dx][0][f]-y[tag+dy][0][f])
    holm(t);blocks={}
    for k in sorted({q['block'] for q in t if q['required']}):
        a=[q for q in t if q['block']==k and q['required']]
        blocks[k]=dict(total=len(a),passed=sum(q['pass'] for q in a),all=all(q['pass'] for q in a))
    blocks['barren']=dict(total=2,passed=int(hard['Tidal']['N768']<6)+int(hard['Tidal']['survival']>=.95),all=hard['Tidal']['all'])
    ok=all(a['all'] for a in blocks.values())
    return t,dict(family=len(t),holm_pass=sum(q['pass'] for q in t),required=sum(a['total'] for a in blocks.values()),
        required_pass=sum(a['passed'] for a in blocks.values()),blocks=blocks,barren=hard,science_conjunction_2d=ok,external_authorized=False)
def outputs(plans,y):
    t,g=gates(y);r,c=scales(y)
    return {'gates.csv':csvtext(t),'graduation.json':encode(g),'capacity.csv':csvtext(r),'learning.csv':csvtext(c),
        'transfer.csv':csvtext(transfer(y)),'openwater.csv':csvtext(water(y))}

"""All tests, family members, contrasts and units defined before the blind lock."""
import json,math
from design import CAPS,LOADS,CUTS,WATER
from evolve import ARMS
from inference import test,holm,BUDGET
from pedigree import csvtext
import numpy as np

def avg(x):return float(np.mean(x))
def share(x,u,v):return float(x[u].sum()/max(1,x[v].sum()))
def marginal(x):return x['conduct']*1000000//np.maximum(x['back'],1)

def summary(x):
    z={k:avg(x[k]) for k in ('R','final_e','alive','early','late','income','loss','absorbed','motor','rent','hurt',
                    'visits','early_rent','late_rent','peak','terminal_n','ticks','latency','reach','divs','deaths')}
    z.update(n=len(x),positive=int((x['R']>0).sum()),survivors=int(x['alive'].sum()),median_R=float(np.median(x['R'])),
           N768=avg(x['cells'])/768,live_N=share(x,'cells','ticks'),edges768=avg(x['edges'])/768,
           internal768=avg(x['hidden'])/768,terminals768=avg(x['ports'])/768,
           stable_survived=int(((x['alive']>0)&(x['stable']>0)).sum()),late_minus_early=avg(x['late']-x['early']),
           peak_max=int(x['peak'].max()),sampled_return_edges=int(x['back'].sum()),nonzero=int(x['conduct'].sum()),
           return_activity=share(x,'conduct','back'),return_per_world=avg(marginal(x))/1000000,raw=share(x,'raw_seen','back'),
           return_eligibility=share(x,'trace','back'),inter_active=share(x,'iconduct','iback'),inter_trace=share(x,'itrace','iback'),
           sampled_contact_updates=int(x['corr_changes'].sum()),observed_contacts=int(x['observed'].sum()),
           update_rate=share(x,'corr_changes','observed'),moving_internal=share(x,'hidden_active','components')*4,
           slow_gate=share(x,'slow','components'),fast_gate=share(x,'fast','components'))
    return z
def cell(y,dna,world,old):
    if dna=='Load' and world==1 and not old:return y['L4'][-1]
    return y[f'X.{dna}.{world}.{old}'][0]
def water(y):
    rows=[]
    for name in WATER:
        for cut,a in zip(('Intact','Fixed','NoAssoc','Isolate'),y['water.'+name]):
            rows.append(dict(arm=name,cut=cut,n=len(a),positive=int((a[:,13]>0).sum()),alignment=avg(a[:,13])/1024,
             opposite=int(a[:,2].sum()),mirrored_positive=int(((a[:,13]>0)&(a[:,2]==1)).sum()),N=avg(a[:,12]),
             **{f'bin{i+1}':avg(a[:,5+i])/16384 for i in range(6)}))
    return rows
def gates(y):
    rows=[]
    def add(k,g,d,required=False,unit=1.):
        rows.append(test(k,g,d.astype('i8'),unit,required))
    low=y['L0'][-1];hw=y['water.Load'][0,:,13]
    hard={'barren':dict(N768=avg(low['cells'])/768,survivors=int(low['alive'].sum()),n=len(low),
           passed=bool(avg(low['cells'])/768<6 and avg(low['alive'])>=.95)),
          'calibration':dict(t60_positive=int((hw>0).sum()),n=len(hw),passed=bool((hw>0).sum()>=1014))}
    add('L0/cell_margin','barren',6*768-low['cells'],True,1/768)
    for m in ('L3','L4','L4X'):
        a=y[m]
        for j,cap in enumerate(CAPS[4:],4):
            x=a[j]
            add(f'{m}/{cap}-16','scale',x['R']-a[3]['R'],True)
            add(f'{m}/{cap}/latency16','experience',a[3]['latency']-x['latency'])
            add(f'{m}/{cap}/late_early','epochs',x['late']-x['early'])
            if m=='L4':
                l=y['L1']
                add(f'L4-L1/{cap}-16','interaction',x['R']-a[3]['R']-l[j]['R']+l[3]['R'],True)
                add(f'L1/16-{cap}','crossover',l[3]['R']-l[j]['R'])
            if m=='L4X':continue
            for k in CUTS:
                other=y[f'{k}.{m}'][j-4]
                add(f'{m}/{cap}/{k}','causal',x['R']-other['R'],True)
                if k=='Freeze96':
                    for h in range(1,4):assert np.array_equal(x[f'blockE{h}'],other[f'blockE{h}'])
                    add(f'{m}/{cap}/late_vs_freeze','experience',x['late']-other['late'])
                    add(f'{m}/{cap}/latency_vs_freeze','experience',other['latency']-x['latency'])
        if m=='L4X':continue
        for name,ix in [('PriorKernel',3),('Unicell',3),('InScale',5)]:
            add(m+'/vs_trained_'+name,'controls',a[ix]['R']-y[f'{name}.{m}'][0]['R'])
        for i,j in enumerate((3,5)):
            add(f'{m}/rewire_loss_{CAPS[j]}','transfer',a[j]['R']-y[f'Rewired.{m}'][i]['R'])
    for name in ARMS[:4]:
        gain=[]
        for w in (0,1):
            a=cell(y,name,w,0);b=cell(y,name,w,1)
            add(f'{name}/W{w}/R','operator',a['R']-b['R'],name=='Load')
            add(f'{name}/W{w}/transmission','operator',marginal(a)-marginal(b),name=='Load',1e-6)
            gain.append(a['R']-b['R'])
        add(f'{name}/world_kernel','orthogonal',gain[1]-gain[0])
    for w in [0,1]:
        x=[cell(y,k,w,int(i%2))['R'] for i,k in enumerate(ARMS[:4])]
        add(f'W{w}/trained_operator','orthogonal',x[0]-x[1]+x[2]-x[3],unit=.5)
        add(f'W{w}/trained_world','orthogonal',x[0]+x[1]-x[2]-x[3],unit=.5)
        add(f'W{w}/trained_interaction','orthogonal',x[0]-x[1]-x[2]+x[3])
    for name in WATER:
        a=y['water.'+name][:,:,13].astype('i8')
        add(name+'/direction','calibration',a[0],name=='Load',1/1024)
        add(name+'/vs_fixed','calibration',a[0]-a[1],name=='Load',1/1024)
        add(name+'/vs_no_assoc','calibration',a[0]-a[2],name=='Load',1/1024)
    for i in range(1,9):
        for l in ['L3','L4','L4X']:
            q=y[f'Island{i}.{l}']
            for j,cap in enumerate(CAPS[4:],4):
                add(f'I{i}/{l}/{cap}-16','lineage',q[j]['R']-q[3]['R'])
    holm(rows)
    blocks={}
    for g in sorted(set(r['block'] for r in rows if r['required'])):
        z=[r for r in rows if r['block']==g and r['required']]
        ok=sum(r['pass'] for r in z)
        blocks[g]=dict(passed=ok,total=len(z),all=ok==len(z) and hard.get(g,{}).get('passed',True))
    all_pass=all(i['all'] for i in blocks.values())
    joint=all(r['pass'] for r in rows if r['block'] in ('scale','interaction','crossover'))
    grad=dict(science_conjunction_2d=all_pass,strict_crossover=joint,absolute=hard,blocks=blocks,
              alpha=.05,family=len(rows),holm_pass=sum(r['pass'] for r in rows),permutation_budget=BUDGET,
              required=sum(r['required'] for r in rows),required_pass=sum(r['pass'] for r in rows if r['required']),
              external_authorized=False,genome_updates=0)
    return rows,grad
def lineage(rows):
    out=[]
    for l in ['L3','L4','L4X','joint']:
        for cap in [64,256,1024,'all']:
            pos=[];passed=[]
            for j in range(1,9):
                sel=[v for v in rows if v['block']=='lineage' and v['name'].startswith(f'I{j}/') and
                    (l=='joint' or f'/{l}/' in v['name']) and (cap=='all' or v['name'].endswith(f'/{cap}-16'))]
                assert sel
                if all(v['effect']>0 for v in sel):pos.append(j)
                if all(v['pass'] for v in sel):passed.append(j)
            out.append(dict(load=l,cap=cap,k_positive=len(pos),k_significant=len(passed),sites=8,
                        positive_sites=' '.join(map(str,pos)),significant_sites=' '.join(map(str,passed))))
    return out
def outputs(plans,y):
    rows,grad=gates(y)
    bycase=[];curves=[];learning=[];matrix=[]
    for name in plans[0]:
        for z in y[name]:
            cap=int(z['cap'][0]);line=dict(panel=name,cap=cap,**summary(z))
            bycase.append(line)
            if name in LOADS or name.startswith('Island'):curves.append(line)
            if name in LOADS or name.split('.')[0] in CUTS:
                for i in range(1,25):
                    q=z[f'blockE{i}']
                    learning.append(dict(panel=name,cap=cap,tick=32*i,measured_energies=len(q),energy=avg(q),
                       survivors=int((q>0).sum()),stable_by_end_alive=int((z['latency']<=32*i).sum()),positive=int((q>41000).sum())))
    for k in ARMS[:4]:
        for w in (0,1):
            for old in (0,1):
                matrix.append(dict(dna_origin=k,test_world=('10b_clean','11')[w],kernel=('C11','C10c')[old],
                  **summary(cell(y,k,w,old))))
    csvs=dict(holm=rows,capacity=curves,all_cells=bycase,experience=learning,replication=lineage(rows),orthogonal=matrix,openwater=water(y))
    result={k+'.csv':csvtext(v) for k,v in csvs.items()}
    result['graduation.json']=json.dumps(grad,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n'
    return result

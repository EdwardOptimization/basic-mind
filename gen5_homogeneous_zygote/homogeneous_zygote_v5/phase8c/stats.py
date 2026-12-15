"""Registered family. All flips use one complete matched world as the unit."""
from design import *
from inference import C,DEN,holm,test,change,growth
import json,csv,io

def contrasts(y,plans,dnas):
    rows=[]
    def rivalry(tag,d,factor=1):
        rows.extend([test('rivalry/'+tag+'/'+arm,'rivalry',d*k,factor,False)
                     for arm,k in [('B_minus_A',1),('A_minus_B',-1)]])
    for name in ('solo','pvp'):
        a=y[name];base=a['R'][0]
        for i in (1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18):
            block='senses' if i in (1,2) else ('tissue' if 7<=i<=13 else 'spectrum')
            rows.append(test(name+'/R/'+ACTIONS[i],block,base-a['R'][i]))
        b=pooled(y,name)
        rows.extend(change(name,b))
        rows.append(test(name+'/opening_rate','opening_rate',(b['hard']-2*b['first_hard'])*b['alive'],1/384))
        rivalry(name,base-a['R'][-1])
    tr=y['orbit']['tracking']
    for k,v in [('positive',tr[0]),('zero',tr[0]-tr[1]),('permuted',tr[0]-tr[2])]:
        rows.append(test('orbit/'+k,'senses',v,1/(1024*576)))
    for tag in ('B','A'):
        z=y[tag];req=(tag=='B')
        for w in (3,4):
            for metric in ['R','hard']:
                rows.append(test(f'{tag}/W{w}/slope/'+metric,tag+'_scaling',C@z[w][metric],1/DEN,req))
            rows.extend(growth(f'{tag}/W{w}',deep(y,tag,w),tag+'_scaling',req))
        for field in ['R','hard']:
            rows.append(test(f'{tag}/W4_vs_W1/'+field,tag+'_interaction',
                             C@(z[4][field]-z[1][field]),1/DEN,req and field=='R'))
        for w,h in [(4,2),(2,0)]:
            rows.append(test(f'{tag}/W{w}_vs_W{h}/N768',tag+'_interaction',
                             z[w,-1]['cell_ticks']-z[h,-1]['cell_ticks'],1/T,req))
    for w in range(5):
        delta=y['B'][w]['R']-y['A'][w]['R']
        rivalry(f'W{w}/integral',delta.sum(0),1/len(CAPS))
        rivalry(f'W{w}/cap256',delta[-1])
    B,A=matchup(dnas,plans,y)
    rivalry('duel',np.rint(4*(B-A)).astype('i8'),.25)
    return holm(rows)

def graduate(rows,y):
    def block(key):
        tests=[r for r in rows if r['block']==key and r['required']]
        missing=[r['name'] for r in tests if not r['pass']]
        assert len(tests)
        return dict(passed=len(tests)-len(missing),total=len(tests),missing=missing,all=not missing)
    blocks={b:block(b) for b in ('senses','spectrum','tissue','adaptation','opening_rate','B_scaling','B_interaction')}
    shape={}
    for tag in ('B','A'):
        m=y[tag][:,-1];n=m['cell_ticks'].mean(1)/T
        peak=m['peak'].max(1)
        shape[tag]=dict(means=n.tolist(),peaks=peak.tolist(),all=bool(n[0]<10 and n[4]>=96 and peak[4]>=140))
    return dict(science_conjunction=all(b['all'] for b in blocks.values()) and shape['B']['all'],
                family=len(rows),holm_hits=sum(r['pass'] for r in rows),blocks=blocks,morphology=shape,
                required=sum(r['required'] for r in rows),required_hits=sum(r['pass'] and r['required'] for r in rows))

def csvtext(rows):
    txt=io.StringIO()
    w=csv.DictWriter(txt,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return txt.getvalue()

def trajectory(a):
    return dict(n=a.size,alive=int(a['alive'].sum()),earn=int((a['R']>0).sum()),
                R=float(a['R'].mean()),hard=float(a['hard'].mean()),acid=float(a['acid'].mean()),
                whole_n=float(a['cell_ticks'].mean()/T),
                living_n=float(a['cell_ticks'].sum()/a['steps'].sum()),
                mean_peak=float(a['peak'].mean()),peak=int(a['peak'].max()),
                avg_edges=float(a['edge_ticks'].sum()/a['steps'].sum()),
                avg_muscles=float(a['units'].sum()/a['steps'].sum()),
                max_muscles=int(a['peak_units'].max()),rent=float(a['rent'].mean()),steps=float(a['steps'].mean()),
                both_timescales=float((a['fast_slow']>0).mean()),all_six=float((a['path_bands']==6).mean()),
                max_hops=int(a['max_hops'].max()),max_roots=int(a['receptor_count'].max()),
                mean_live_bytes_x=float(a['bytes_live'].mean()/80),mean_live_scalars_x=float(a['scalars_live'].mean()/80))
def lifetime(a):
    b=a[a['alive']>0]
    u={}
    for sample,rows in [('balanced',b),('all_births',a)]:
        t={}
        for k in ['hard','acid','sour','taste','fast','cracks','hurt']:
            v=rows['first_'+k].sum()
            t[k]=[int(v),int(rows[k].sum()-v)]
        t['exposure']=[int(rows['first_steps'].sum()),int((rows['steps']-rows['first_steps']).sum())]
        t['caloric_net']=[int((h*rows['calories']-d*12000).sum()) for h,d in
                          [(rows['first_hard'],rows['first_acid']),
                           (rows['hard']-rows['first_hard'],rows['acid']-rows['first_acid'])]]
        u[sample]=t
    return dict(births=a.size,alive=b.size,**u)

def outputs(dnas,plans,y):
    rows=contrasts(y,plans,dnas)
    graduation=graduate(rows,y)
    surface=[];history=[];dynamics=[]
    for tag in ('B','A'):
        for w in range(5):
            for j,n in enumerate(CAPS):
                a=y[tag][w,j];key=dict(arm=tag,mode=w,cap=n)
                surface.append(dict(**key,**trajectory(a)))
                for k in range(8):
                    history.append(dict(**key,t1=96*(k+1),whole_n=float(a['epoch'+(str(k) if k else '')].mean()/96)))
                for k in range(16):
                    dynamics.append(dict(**key,alpha_lo=max(1,32*k),alpha_hi=32*k+31,
                                         count=int(a['alpha'+(str(k) if k else '')].sum())))
    deep_rows=[dict(arm=tag,mode=w,cap=k,**trajectory(a)) for tag in ('B','A')
               for w in (3,4) for k,a in zip((16,64,256),deep(y,tag,w))]
    controls=[];exposure={};attr={}
    for n in ['solo','pvp']:
        for j,label in enumerate(ACTIONS+['MultiScale-A']):
            a=y[n][j];controls.append(dict(panel=n,name=label,**trajectory(a)))
        b=pooled(y,n)
        exposure[n]=lifetime(b)
        for w in (3,4):exposure[f'{n}/W{w}']=lifetime(b[b['history']==w])
        attr[n]=dict(winners=int((b['R']>0).sum()),connected_winners=int(((b['R']>0)&(b['path_bands']==6)).sum()),
                     unmediated_fast_bursts=int(b['fresh'].sum()),all_fast_bursts=int(b['fast'].sum()),
                     total_bursts=int(b['acid'].sum()),high_cap=int((b['peak']>=128).sum()))
    tracking={k:float(v['tracking'].mean()/1024/576) for k,v in zip(('full','zero','permuted'),y['orbit'])}
    mass={}
    for tag in ('B','A'):
        for w in (3,4):
            a=y[tag][w,-1];u=a[a['peak']>=128];idx=np.argmax(a['peak']);b=a[idx]
            mass[f'{tag}/W{w}']=dict(n=len(a),mature=len(u),maxN=int(b['peak']),genome_bytes=80,
              mature_means={k:float(u[k].mean()/80) if len(u) else None for k in ['bytes_live','scalars_live']},
              first_max_example={k:int(b[k]) for k in ['stamp','peak','muscles_at_peak','receptor_count','edges_at_peak','bytes_live','scalars_live']})
    x,z=matchup(dnas,plans,y)
    duel=[dict(seed=int(p['seed']),mode=int(p['mode']),B=float(b),A=float(a),delta=float(b-a))
          for p,b,a in zip(plans['duel'][0],x,z)]
    summaries=dict(duel_mean_R=[float(x.mean()),float(z.mean())],tracking=tracking,path_audit=attr)
    audit_info=audit(y,plans)
    outputs={'deep.csv':csvtext(deep_rows),'tests.csv':csvtext(rows),'surface.csv':csvtext(surface),'development.csv':csvtext(history),
             'alpha.csv':csvtext(dynamics),'mechanisms.csv':csvtext(controls),'duel.csv':csvtext(duel)}
    for file,res in [('graduation',graduation),('adaptation',exposure),('morphology',mass),('audit',audit_info),
                    ('summary',summaries),('tests',rows)]:
        outputs[file+'.json']=json.dumps(res,sort_keys=True,indent=2,allow_nan=False)+'\n'
    return outputs

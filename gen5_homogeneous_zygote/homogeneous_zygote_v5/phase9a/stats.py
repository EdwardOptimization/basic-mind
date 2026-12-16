"""Locked inference, descriptive energy books and tissue telemetrics. No simulation here."""
from grades import *
import hashlib,json,csv,io

def csvtext(rows):
    fp=io.StringIO()
    w=csv.DictWriter(fp,list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return fp.getvalue()
def text(d):
    return json.dumps(d,sort_keys=True,indent=2,allow_nan=False,ensure_ascii=False)+'\n'

def ratio(num,den):
    return float(num/den) if den else None

def describe(a):
    def s(k):return int(a[k].sum())
    return dict(n=len(a),alive=s('alive'),positive=int((a['R']>0).sum()),mean_R=float(a['R'].mean()),
     sd_R=float(a['R'].std(ddof=1)) if len(a)>1 else None,
     hard=s('hard'),shattered=s('broken'),failed_rate=ratio(s('broken'),s('hard')+s('broken')),
     acid=s('acid'),meals=float(a['hard'].mean()),N768=float(a['cell_ticks'].mean()/768),
     N_live=ratio(s('cell_ticks'),s('steps')),mean_peak=float(a['peak'].mean()),peak=int(a['peak'].max()),
     muscles=ratio(s('units'),s('steps')),edges=ratio(s('edge_ticks'),s('steps')),
     divided=int((a['births']>0).sum()),terminal_N=float(a['terminal_n'].mean()),
     frames=s('steps'),tissue=float(a['rent'].mean()),paid=float(a['paid'].mean()),shock=float(a['hurt'].mean()),
     six_paths=int((a['path_bands']==6).sum()),max_hops=int(a['max_hops'].max()),max_units=int(a['peak_units'].max()),
     early_sweet=s('first_taste'),late_sweet=s('taste')-s('first_taste'),
     early_sour=s('first_sour'),late_sour=s('sour')-s('first_sour'),
     under_load=s('under_load'),issued_release_on_failure=s('injury_while_releasing'),
     issued_push_on_release=s('releases_queued'),braking=s('braking_steps'),
     pressure_ticks=s('contact_steps'),fast_ruptures=s('fast'),
     load_frames=s('probe_ticks'),instant_twin_reduced=s('probe_smaller'),instant_twin_raised=s('probe_bigger'),
     mean_inhibited=ratio(s('probe_norm'),s('probe_ticks')),mean_without_prediction=ratio(s('probe_frozen'),s('probe_ticks')),
     queue_verified=s('queue_ticks'),commands_reduced_pending=s('delay_release'),
     fracture_applied=ratio(s('broken_past'),s('broken')),fracture_issued=ratio(s('queue_crash'),s('broken')),
     release_applied=ratio(s('released_past'),s('hard')),release_issued=ratio(s('queue_rescue'),s('hard')))

def life(a):
    d={}
    for label,z in [('all',a),('survivors',a[a['alive']>0]),('lost',a[a['alive']==0])]:
        r=dict(n=len(z))
        for k in ('hard','acid','broken','cracks','sour','taste','toxic_cost','paid','rent','motor','hurt','steps'):
            a0=int(z['first_'+k].sum())
            r[k]=[a0,int(z[k].sum())-a0]
        r['crush_rate']=[ratio(f,f+h) for f,h in zip(r['broken'],r['hard'])]
        r['acid_per_sour']=[ratio(f,g) for f,g in zip(r['acid'],r['sour'])]
        r['hard_per_100_pressure']=[ratio(100*f,g) for f,g in zip(r['hard'],r['cracks'])]
        d[label]=r
    return d
def rewired(a):
    # The product may stay fixed, even though both the eye and hand change.
    def basis(q):
        x,y=((0,1) if q&4 else (1,0))
        return (x*(1-2*(q&1)),y*(1-(q&2)))
    def transform(q,x,y):
        u,v=(y,x) if q&4 else (x,y)
        return (u*(1-2*(q&1)),v*(1-(q&2)))
    def relative(x,y):
        return tuple(transform(x,*transform(y,*v)) for v in ((1,0),(0,1)))
    changed=np.array([relative(x,y)!=relative(z,t) for x,y,z,t in zip(a['signed_in'],a['signed_out'],a['late_in'],a['late_out'])])
    out={}
    for name,cond in [('all',np.ones(len(a),bool)),('relative_change',changed),('cancelling',~changed)]:
        r=a[cond&(a['first_alive']>0)]
        x=dict(all=len(a[cond]),exposed=len(r))
        if len(r):
            x.update(mean_post=float(r['post_gross'].mean()),
                     early_projection=ratio(r['post_early_align'].sum(),1024*r['post_early_active'].sum()),
                     tail_projection=ratio(r['post_tail_align'].sum(),1024*r['post_tail_active'].sum()),
                     full_R=float(r['R'].mean()),survivors=int(r['alive'].sum()))
        out[name]=x
    return out
def energy(a):
    # The observed payment includes tasted membranes, exudate and ingested cores.
    # A kernel that leaked to another individual is never credited twice.
    d=dict(received=a['paid'],tissue=-a['rent'],metabolism=-4*a['steps'],motor=-a['motor'],
           mechanical=-a['hurt'],toxic=-a['toxic_cost'])
    d['absorbed']=a['energy']-131072-sum(d.values())
    assert np.all(d['absorbed']>=0) and np.all(d['absorbed']*a['alive']==0)
    d['zero_floor']=np.maximum(131072-a['energy'],0)
    assert np.array_equal(sum(d.values()),a['R'])
    d['R']=a['R']
    return {k:float(v.mean()) for k,v in d.items()}

def outputs(dnas,plans,y,swraw):
    row,g,sw=grade(y,swraw)
    scores={'tests.json':text(row),'tests.csv':csvtext(row),'graduation.json':text(g),'switch.json':text(sw),'audit.json':text(audit(y,plans))}
    surface=[];mid=[];case=[];lag=[];cost=[];fprints=[];ages=[];changes={};cable={};contact={};spectrum={}
    for tag in ('B','A'):
        for w in range(5):
            for cap,a in zip(CAPS,y[tag][w]):
                label=dict(arm=tag,world='W'+str(w),cap=cap)
                surface.append({**label,**describe(a)})
                cost.append({**label,**energy(a)})
                for size in (1,16,64,128,192):
                    mask=a['peak']>=size
                    if not mask.any():continue
                    sub=a[mask]
                    fprints.append({**label,'at_least':size,'count':len(sub),'mean_N_peak':float(sub['peak'].mean()),
                        **{metric+suffix:float(fn(sub[field]/96))
                         for metric,field in [('byte','bytes_live'),('scalar','scalars_live')]
                         for suffix,fn in [('_min',np.min),('_mean',np.mean),('_max',np.max)]}})
                if cap==256:
                    def path(field):
                        return np.stack([a[field+(str(j) if j else '')] for j in range(8)]).astype('f8')
                    increments=[np.diff(np.maximum.accumulate(path('seg_'+k),axis=0),axis=0,prepend=0) for k in ('h','a','b')]
                    for k in range(8):
                        ages.append({**label,'ticks_end':96*(k+1),'N_w_zero':float(path('epoch')[k].mean()/96),
                            'mean_stock':float(path('seg_e')[k].mean()),'open':int(increments[0][k].sum()),
                            'acid':int(increments[1][k].sum()),'broken':int(increments[2][k].sum())})
                    assert all(v.sum()==a[k].sum() for v,k in zip(increments,['hard','acid','broken']))
    for w in (3,4):
        for cap,a in zip((16,64,256),deep(y,w)):
            mid.append(dict(world=w,cap=cap,**describe(a)))
    for name in ('solo','pvp'):
        a=group(y,name,0)
        changes[name]=life(a)
        for i,t in enumerate(ACTIONS):
            z=group(y,name,i)
            case.append(dict(arena=name,arm=t,**describe(z)))
            if i in (22,23,24,32):cable[name+'/'+t]=rewired(z)
            if i in (0,6,19,20,21,25,27,33):contact[name+'/'+t]=life(z)
            if i in (0,19,20,25,27):
                for s in (1,2,3):
                    for d in (1,2,3):
                        b=z[(z['tds']==s)&(z['tda']==d)]
                        if len(b):lag.append(dict(arena=name,arm=t,ds=s,da=d,**describe(b)))
        ref=float(y[name][17]['R'].mean());blind=float(y[name][14]['R'].mean())
        spectrum[name]=dict(ref=ref,blind=blind,capture=ratio(float(y[name][0]['R'].mean())-blind,ref-blind),
            profitable=int((a['R']>0).sum()),profitable_six=int(((a['R']>0)&(a['path_bands']==6)).sum()))
    scores.update({'capacity.csv':csvtext(surface),'deep.csv':csvtext(mid),'panels.csv':csvtext(case),
         'delay.csv':csvtext(lag),'wiring.json':text(cable),'adaptation.json':text(changes),
         'brittle.json':text(contact),'spectrum.json':text(spectrum),'footprint.csv':csvtext(fprints),
         'energy.csv':csvtext(cost),'ontogeny.csv':csvtext(ages),
         'orbit.json':text({ACTIONS[k]:float(a['tracking'].mean()/(1024*576)) for k,a in enumerate(y['orbit'])})})
    return scores

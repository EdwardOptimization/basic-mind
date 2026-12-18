"""Track B. No resetting of X or E. Undefined prefix costs never enter an all-birth mean."""
import math
import numpy as np
from guard import OUT,read,canonical
from layout import CONDITIONS,CRIT,LEVELS,B_CODES
from telemetry import as_dict,read_long,raw,check_equal
from worlds import world_type,LONG_TYPE

H36,H16,CL='Hand@36','Hand@16','PureClone@36'
SH,IND,NONE,MIS=CONDITIONS
BUDGET=('S_all_first','S_neg_first','F_all','F_neg','T_all','T_neg',
    'D_chem_plus_T_all','D_chem_plus_F_all','D_contact_plus_T_all','D_contact_plus_F_all','D_chem_plus_S_all_first')
FIELDS_B=('E_end','alive','R_all','SurvRecov','P0','FirstChoice_pre','touch','K_all_first','K_neg_first',
          'K_all_full','K_neg_full','D_contact','D_chem','build','demo_end','base','maintenance','motion',
          'positive','negative','unsent_pos','unsent_neg','test_ticks','dark_ticks','defined_S','defined_T',
          'W16','positive_q','negative_q','unsent_pos_q','unsent_neg_q','t_first16','state_records')+BUDGET
INDEX=('slice','program','condition')
HEADER=INDEX+('U',)
PAIR_KEYS=('E_end','alive','R_all','SurvRecov','FirstChoice_pre','build','base','maintenance','motion','positive',
           'negative','unsent_pos','unsent_neg','D_chem','D_contact',*BUDGET)
B_COLUMNS={
   'long_index.csv':INDEX+('row_offset','row_count','level_fields'),
   'levels.csv':HEADER+('age','focus','subworlds','independent_worlds','reliable_births','S_missing','T_missing')+
        FIELDS_B+('SE_energy','SE_R_all','max_energy_residual'),
   'budgets.csv':HEADER+('metric','full_births','recorded','reliable','needed','budget80','if_unattained',
                       'finite_upper_bound','coverage_pct'),
   'budget_steps.csv':HEADER+('metric','k','births_at_k','reliable_at_or_below','pct_all_births'),
   'energy.csv':HEADER+('after_demo','food_credit','poison_cost','base_since_demo','maintenance_since_demo',
        'motion_since_demo','net_since_demo','E_end','alive','reliable','build','all_base','all_maintenance',
        'all_motion','all_positive','all_negative','cumulative_unsent_chem_pos','cumulative_unsent_chem_neg'),
   'long_deltas.csv':('left','cond_left','right','cond_right','U','metric','delta','SE_world','defined_pairs','n_base'),
   'long_integrity.csv':INDEX+('N','n_cells','histories','demo_ticks','test_ticks','dark_ticks','end_survivors',
                      'missing_S23','missing_T23','max_memory_writes','A_demo_equivalent_rows','max_abs_balance'),
   'recovery.csv':('pair','U','m','t','df','delta_E','SE_world','lower','upper','constant','mean_positive_through_23',
                   'lower_positive_through_23','cum_positive_worlds'),
   'recovery_worlds.csv':('w','U_star','censored')+tuple('delta_E_'+str(i) for i in range(1,24)),
   'sequence.csv':('w','r','U','anchor','j','flip','right_Sh','right_In','match_in')}

def paired(x):
    a=np.asarray(x,dtype=float)
    assert a.shape[0]==256
    return a.reshape(128,2,*a.shape[1:]).mean(axis=1)

def complete_mean(x):
    return float(paired(x).mean()) if np.isfinite(x).all() else 'NA'

def se(x):
    return 0. if (x==x[0]).all() else float(x.std(ddof=1)/math.sqrt(128.))

def metrics(job,bk,states):
    d=as_dict(bk[:,0:1])
    item=as_dict(bk[:,1::2])
    dark=as_dict(bk[:,2::2])
    def full(x):return np.broadcast_to(x,(256,23))
    def total(k):return d[k]+np.cumsum(item[k]+dark[k],axis=1)
    E=dark['end']
    alive=E>0
    success=(item['end']>0)&(item['positive']>=16)&(item['late_poison']==0)
    reliable=alive&np.logical_and.accumulate(success,axis=1)
    all_k,neg_k=item['K_all_first'],item['K_neg_first']
    now=all_k>=0
    ever=np.logical_and.accumulate(now,axis=1)
    assert not np.any(reliable&~ever)
    qneg=item['K_neg']
    qall=qneg+item['K_pos']
    fn=np.cumsum(qneg,axis=1)
    fa=np.cumsum(qall,axis=1)
    sn=np.where(ever,np.cumsum(neg_k,1),np.nan)
    sa=np.where(ever,np.cumsum(all_k,1),np.nan)
    ta=np.where(now,fa-qall+all_k,np.nan)
    tn=np.where(now,fn-qneg+neg_k,np.nan)
    dc=full(d['chem_contacts'])
    contacts=full(d['contacts'])
    assert (dc==(0 if job['condition']==NONE else 25)).all() and (contacts==25).all()
    assert np.all(~ever|(sa==sn+15*np.arange(1,24))) and np.all(~now|(ta<=fa))
    assert np.all(fa==total('positive')+total('negative')-total('unsent_pos')-total('unsent_neg')-dc)
    assert np.all(fn==total('negative')-total('unsent_neg')-d['negative'])
    assert np.all(fn<=fa) and np.all(fa<=np.arange(1,24)*47)
    rec=states[:,1:,8] if job['controller']<7 else np.zeros_like(E)
    x=dict(E_end=E,alive=100.*alive,R_all=100.*reliable,SurvRecov=100.*success,P0=100.*(success&(qneg==0)),
           FirstChoice_pre=100.*(item['choice']==1),touch=100.*(item['choice']!=0),
           K_all_first=np.where(now,all_k,np.nan),K_neg_first=np.where(now,neg_k,np.nan),
           K_all_full=qall,K_neg_full=qneg,D_contact=contacts,D_chem=dc,build=full(1000.-d['initial']),
           demo_end=full(d['end']),base=total('base'),maintenance=total('maintenance'),motion=total('motion'),
           positive=total('positive'),negative=total('negative'),unsent_pos=total('unsent_pos'),unsent_neg=total('unsent_neg'),
           test_ticks=np.cumsum(item['ticks'],axis=1),dark_ticks=np.cumsum(dark['ticks'],axis=1),defined_S=100.*ever,
           defined_T=100.*now,W16=100.*now,positive_q=item['positive'],negative_q=item['negative'],
           unsent_pos_q=item['unsent_pos'],unsent_neg_q=item['unsent_neg'],t_first16=np.where(now,item['t_first16'],np.nan),
           state_records=rec,S_all_first=sa,S_neg_first=sn,F_all=fa,F_neg=fn,T_all=ta,T_neg=tn,
           D_chem_plus_T_all=dc+ta,D_chem_plus_F_all=dc+fa,D_contact_plus_T_all=contacts+ta,
           D_contact_plus_F_all=contacts+fa,D_chem_plus_S_all_first=dc+sa)
    assert set(x)==set(FIELDS_B) and all(a.shape==(256,23) for a in x.values())
    residual=E-(1000.-x['build']+6*x['positive']-7*x['negative']-x['base']-x['maintenance']-x['motion'])
    assert abs(residual).max()<1e-8
    return x,np.abs(residual)

def budget_rows(lines,key,x,i):
    ok=x['R_all'][:,i]==100.
    u=i+1
    need=(256*80+99)//100
    for name in BUDGET:
        values=x[name][:,i]
        v=values[ok]
        assert np.isfinite(v).all() and np.array_equal(v,np.rint(v))
        upper=47*u+(int(x['D_chem'][0,i]) if name.startswith('D_chem_') else 25 if name.startswith('D_contact_') else 0)
        assert np.all((v>=0)&(v<=upper))
        # Exact discrete CDF. Store each jump, including the atom at zero if present.
        bins,n=np.unique(v.astype(np.int32),return_counts=True)
        cum=np.cumsum(n)
        for k,count,c in zip(bins,n,cum):
            lines['budget_steps.csv'].append([*key,name,k,count,c,100*c/256.])
        level=int(bins[np.searchsorted(cum,need)]) if len(v)>=need else 'unattained'
        if level!='unattained':
            assert (v<level).sum()<need<=(v<=level).sum()
        lines['budgets.csv'].append([*key,name,256,int(np.isfinite(values).sum()),len(v),need,
                               level,'>'+str(upper) if len(v)<need else '',upper,len(v)*100/256.])

def tabulate(lines,job,x,residual,bk):
    d=as_dict(bk[:,0])
    idx=[job['id'],job['name'],job['condition']]
    for i in range(23):
        u=i+1
        key=idx+[u]
        values={k:complete_mean(x[k][:,i]) for k in FIELDS_B}
        lines['levels.csv'].append([*key,876+50*u,int(u in LEVELS),256,128,int((x['R_all'][:,i]>0).sum()),
            int((x['defined_S'][:,i]==0).sum()),int((x['defined_T'][:,i]==0).sum()),
            *(values[k] for k in FIELDS_B),se(paired(x['E_end'][:,i])),se(paired(x['R_all'][:,i])),float(residual[:,i].max())])
        budget_rows(lines,key,x,i)
        def after(k):return values[k]-d[k].mean()
        lines['energy.csv'].append([*key,values['demo_end'],6*after('positive'),7*after('negative'),
             after('base'),after('maintenance'),after('motion'),values['E_end']-values['demo_end'],
             *(values[k] for k in ('E_end','alive','R_all','build','base','maintenance','motion','positive','negative',
                                    'unsent_pos','unsent_neg'))])

def sustained(v):
    return np.logical_and.accumulate((v>0.)[...,::-1],axis=-1)[...,::-1]
def ustars(lines,data):
    def label(j):return int(j) if j<=23 else '>23'
    if not all((k,SH) in data for k in (H36,H16)):return None
    diff=paired(data[H36,SH]['E_end']-data[H16,SH]['E_end'])
    m,t=CRIT['U_star']
    mu=diff.mean(0)
    sevec=np.array([se(v) for v in diff.T])
    low,high=mu-t*sevec,mu+t*sevec
    tail1,tail2,s=sustained(mu),sustained(low),sustained(diff)
    def first_u(series):
        return 24-np.asarray(series).sum(axis=-1)
    for i in range(23):
        lines['recovery.csv'].append(['Sh_Lim_36-16',i+1,m,t,127,mu[i],sevec[i],low[i],high[i],int(sevec[i]==0),
                         int(tail1[i]),int(tail2[i]),int(s[:,i].sum())])
    world=first_u(s)
    for w,v in enumerate(world):
        lines['recovery_worlds.csv'].append([w,label(v),int(v==24),*diff[w]])
    q=np.sort(world)
    return dict(pair='Hand@36 minus Hand@16, Sh_Lim',U_star_mean=label(first_u(tail1)),U_star_CI=label(first_u(tail2)),
            quartiles=[label(q[i]) for i in (31,63,95)],pct_by_23=float(100*(world<=23).mean()),
            censored=int((world==24).sum()),rule='nearest rank 32/64/96 over 128, >23 retained above 23')

def deltas(lines,data):
    pairs=[((H36,s),(H16,s)) for s in CONDITIONS]+[((H36,SH),(CL,SH))]
    pairs.extend(((k,SH),(k,c)) for k in B_CODES for c in (IND,NONE,MIS))
    for left,right in pairs:
        if left not in data or right not in data:continue
        for name in PAIR_KEYS:
            delta=data[left][name]-data[right][name]
            for i in range(23):
                v=paired(delta[:,i])
                good=np.isfinite(v)
                n=int(good.sum())
                avg,err=(float(v.mean()),se(v)) if n==128 else ('NA','NA')
                lines['long_deltas.csv'].append([*left,*right,i+1,name,avg,err,n,128])

def ab_crosscheck(a_jobs,job,root,bk,snap):
    for a in a_jobs:
        if (a['controller'],a['N'],a['M'],a['clone'])!=(job['controller'],job['N'],24,job['clone']):continue
        if a['clone'] and job['demo']!=0:continue
        dim=489 if a['controller']<7 else a['n_cells']*10
        i=job['demo']
        folder=root.parent/'A'
        check_equal(bk[:,0],raw(folder,a,'book').reshape(256,-1,25)[:,i],'A/B demo books')
        check_equal(snap[:,0],raw(folder,a,'state').reshape(256,-1,dim)[:,i,:snap.shape[-1]],'A/B demo checkpoint')
        return 256
    return 0

def long_tables(stage,grid,verify):
    root=OUT/stage/'B'
    lines={k:[] for k in B_COLUMNS}
    ticks=0
    err=0.
    summaries={}
    if not grid['B']:
        assert not root.exists()
        return {},dict(actual_ticks=0,slices=0,histories=0,U_star=None),lines
    meta=read(root.parent/'worlds.json')
    tape=np.fromfile(root.parent/'M24.bin',dtype=world_type(24))
    seq=np.fromfile(root.parent/'sequence.bin',dtype=LONG_TYPE)
    assert len(tape)==len(seq)==256
    for row in range(256):
        w=row//2
        rec=meta[w]['load']['24']
        child=rec['sub'][row%2]
        for q,j in enumerate(rec['sequence']):
            sign=seq['query_food_side'][row,:,q].astype(int)
            assert int(sign[0]==sign[1])==child['match_in'][j] and j!=rec['anchor']
            lines['sequence.csv'].append([w,child['r'],q+1,rec['anchor'],j,child['sequence_flip'][q],*sign,child['match_in'][j]])
    total_cross=0
    with (root/'levels.bin').open('rb' if verify else 'xb') as f:
        for block,job in enumerate(grid['B']):
            bk,snap=read_long(root,job,tape,seq)
            same=ab_crosscheck(grid['A'],job,root,bk,snap)
            total_cross+=same
            x,residual=metrics(job,bk,snap)
            tabulate(lines,job,x,residual,bk)
            label=job['name'],job['condition']
            assert label not in summaries
            summaries[label]=x
            buf=np.stack([x[k] for k in FIELDS_B],axis=-1)
            # Binary score stream uses -1 only for undefined nonnegative event costs or timestamps.
            packet=np.where(np.isfinite(buf),buf,-1.).astype('<f8',copy=False).tobytes()
            if verify:assert f.read(len(packet))==packet
            else:f.write(packet)
            lines['long_index.csv'].append([job['id'],*label,block*256*23,256*23,len(FIELDS_B)])
            n=as_dict(bk)['ticks']
            part=int(n.sum())
            ticks+=part
            peak=float(residual.max())
            err=max(err,peak)
            lines['long_integrity.csv'].append([job['id'],*label,job['N'],job['n_cells'],256,int(n[:,0].sum()),
                int(n[:,1::2].sum()),int(n[:,2::2].sum()),int((x['alive'][:,-1]>0).sum()),
                int(np.isnan(x['S_all_first'][:,-1]).sum()),int(np.isnan(x['T_all'][:,-1]).sum()),
                int(x['state_records'].max()),same,peak])
        if verify:assert not f.read(1)
    if not verify:(root/'levels.bin').chmod(0o444)
    deltas(lines,summaries)
    ust=ustars(lines,summaries)
    assert ticks<=2026*256*len(grid['B'])
    return summaries,canonical(dict(actual_ticks=ticks,slices=len(grid['B']),histories=256*len(grid['B']),
                         max_energy_residual=err,AB_equal_demo_rows=total_cross,U_star=ust)),lines


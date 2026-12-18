"""Physical to logical mapping and full-birth tabulation. No query or sign inflates a world count."""
import math
import numpy as np
from layout import (HAND,NEG,ALL,LOADS,SIZES,DEMOS,branches,logical,num_u,workload_A)
from telemetry import as_dict,read_raw,world_type
from strata import Coverage
from guard import OUT,save,sha

METRICS=('P0','FirstChoice_pre','SurvRecov','alive','touch','wrong','wrong_recovered','AUC_K',
         'K_neg','K_pos','K_total_delivered','unsent_pos','unsent_neg','K_all_first_mass','first16_mass',
         'positive_bites','poison_bites','late_poison','D_contact','D_chem','build','demo_base',
         'demo_motion','demo_maintenance','E_after_demo','test_ticks','test_base','test_motion','test_maintenance',
         'E_final','R_test','D_chem_plus_K_total','D_contact_plus_K_total')+tuple(f'neg_{k}' for k in NEG)+tuple(f'all_{k}' for k in ALL)
IDENT=('program','N_charged','M','PureClone','condition','environment')
ROWS=IDENT+('scope','base_worlds','programs','queries_per_subworld')+METRICS+(
    'K_neg80','K_all80','corrected_pct_given_first_wrong','K_all_first_given_recovery',
    'first16_given_recovery','SE_world_P0','SE_world_FirstChoice','SE_world_SurvRecov','SE_world_R_test')
SCORE_COLUMNS={
    'outcomes.csv':ROWS,'paired_flip.csv':IDENT+('r',)+METRICS,
    'index.csv':('offset_records','slice')+IDENT+('width','query_ids','physical_slot_pairs'),
    'contrasts.csv':('program','N','M','scope','metric','Limited_Sh','NoDemo_Sh','Limited_RB','NoDemo_RB',
                    'Limited_draw','NoDemo_draw','delta_demo','delta_In_RB','delta_In_draw','DiD_RB','DiD_draw',
                    'SE_world_demo','SE_world_DiD_RB','SE_world_DiD_draw'),
    'integrity.csv':('id','program','N','M','clone','demos','tests','logical_rows','nominal_ticks',
        'demo_ticks','test_ticks','paired_queries','prefix_ticks','terminal_unsent_pos','terminal_unsent_neg','max_abs_balance'),
    'assignment.csv':('M','world','r','anchor','query','j','seen','ctx_swap','arm_flip','food_side_Sh','food_side_In','match_in')}

def physical_metrics(job,bk):
    m=job['M']
    D=1 if job['clone'] else 5
    demo_idx=[d for d,q,s in branches(m,job['clone'])]
    d=as_dict(bk[:,demo_idx,:])
    a=as_dict(bk[:,D:,:])
    live=a['end']>0.
    correct=a['choice']==1
    wrong=a['choice']==-1
    rec=live&(a['positive']>=16)&(a['late_poison']==0)
    assert not (rec&(a['K_all_first']<15)).any()
    neg=a['K_neg']
    total=a['K_neg']+a['K_pos']
    cn=[100.*(rec&(neg<=k)) for k in NEG]
    ca=[100.*(rec&(a['K_all_first']<=k)) for k in ALL]
    return np.stack([cn[0],100.*correct,100.*rec,100.*live,100.*(wrong|correct),100.*wrong,
        100.*(rec&wrong),np.mean(cn[:5],axis=0),neg,a['K_pos'],total,a['unsent_pos'],a['unsent_neg'],
        a['K_all_first']*rec,a['t_first16']*rec,a['positive'],a['negative'],a['late_poison'],
        d['contacts'],d['chem_contacts'],1000.-d['initial'],d['base'],d['motion'],d['maintenance'],
        d['end'],a['ticks'],a['base'],a['motion'],a['maintenance'],a['end'],a['net'],
        d['chem_contacts']+total,d['contacts']+total,*cn,*ca],axis=2)

def summarize(mtx,members,qn):
    assert mtx.shape==(128,len(METRICS))
    v=mtx.mean(0)
    entries=dict(zip(METRICS,v))
    def budget(group,grid):
        return next((str(k) for k in grid if entries[group+str(k)]>=80),f'>{grid[-1]}')
    def conditional(key,on):
        return 100*entries[key]/entries[on] if entries[on] else 'NA'
    errors=[mtx[:,METRICS.index(k)].std(ddof=1)/math.sqrt(128.) for k in ('P0','FirstChoice_pre','SurvRecov','R_test')]
    return [128,members,qn,*v,budget('neg_',NEG),budget('all_',ALL),
            conditional('wrong_recovered','wrong'),conditional('K_all_first_mass','SurvRecov'),
            conditional('first16_mass','SurvRecov'),*errors]

class Panel:
    def __init__(self,data):
        self.data=data
    def get(self,prog,n,m,cond='Limited',env='Sh',field='P0',clone=0):
        return self.data[(prog,n,m,clone,cond,env)][:,:,METRICS.index(field)]
    def demo(self,prog,n,m,env='Sh',field='P0'):
        return self.get(prog,n,m,'Limited',env,field)-self.get(prog,n,m,'NoDemo',env,field)
    def did(self,prog,n,m):
        return self.demo(prog,n,m)-self.demo(prog,n,m,'In_RB')
    def contrasts(self):
        for prog,n,m,clone,cond,env in self.data:
            if clone or cond!='Limited' or env!='Sh':continue
            for field in ('P0','FirstChoice_pre','SurvRecov','AUC_K','alive','touch','R_test'):
                raw=[self.get(prog,n,m,c,e,field) for e in ('Sh','In_RB','In_draw') for c in ('Limited','NoDemo')]
                a,b,d=(raw[i]-raw[i+1] for i in (0,2,4))
                block=np.stack([*raw,a,b,d,a-b,a-d],axis=-1)
                x=block[0]
                yield [prog,n,m,'paired',field,*x.mean(0),*(x[:,[6,9,10]].std(0,ddof=1)/math.sqrt(128))]

def aggregate(stage,selected,verify):
    root=OUT/stage/'A'
    fields={m:np.fromfile(root.parent/f'M{m}.bin',dtype=world_type(m)) for m in LOADS}
    from guard import read
    maps=read(root.parent/'worlds.json')
    cov=Coverage(maps)
    rows={key:[] for key in SCORE_COLUMNS}
    acc={}
    offset=0
    blocks=0
    for m,records in fields.items():
        assert len(records)==256 and len(maps)==128
        for w,row in enumerate(records):
            x=maps[w//2]['load'][str(m)]
            h=x['sub'][w%2]
            for q,j in enumerate(x['query_ids']):
                sides=row['query_food_side'][:,q].astype(int)
                eq=int(sides[0]==sides[1])
                assert h['queried_matches'][q]==eq and j!=x['anchor']
                rows['assignment.csv'].append([m,w//2,h['r'],x['anchor'],q,j,int(q==0),
                    maps[w//2]['ctx_swap'],h['query_flip'][q],*sides,eq])
    ticks_d=ticks_t=pairs=compared=0
    err=0.
    with (root/'world_scores.bin').open('rb' if verify else 'xb') as f:
        for job in selected:
            m,n,clone=job['M'],job['N'],job['clone']
            name=job['name']
            D=1 if clone else 5
            tape=fields[m]
            bk,states=read_raw(root,job,tape)
            mat=physical_metrics(job,bk)
            if name==HAND:cov.add(job,states,mat,METRICS)
            assert mat.shape==(256,len(branches(m,clone)),len(METRICS))
            loc={}
            for cond,env,q,ids in logical(m,clone):
                item=mat[:,ids[0],:]
                if len(ids)>1:
                    other=mat[:,ids[1],:]
                    if env=='In_RB':
                        item=.5*(item+other)
                    else:
                        assert env=='In_draw'
                        match=tape['query_food_side'][:,0,q]==tape['query_food_side'][:,1,q]
                        item=np.where(match[:,None],item,other)
                loc.setdefault((cond,env),[]).append((q,ids,item))
            for (cond,env),items in loc.items():
                key=(name,n,m,clone,cond,env)
                qn=len(items)
                assert qn==(1 if cond=='Seen' else num_u(m))
                bychild=np.mean([z[2] for z in items],axis=0).reshape(128,2,-1)
                byworld=bychild.mean(axis=1)
                for i in range(2):
                    rows['paired_flip.csv'].append([*key,1-2*i,*bychild[:,i].mean(axis=0)])
                assert np.isfinite(byworld).all()
                packet=byworld.astype('<f8',copy=False).tobytes()
                if verify:assert f.read(len(packet))==packet
                else:f.write(packet)
                rows['index.csv'].append([offset,job['id'],*key,len(METRICS),
                           '|'.join(str(x[0]) for x in items),'|'.join('+'.join(map(str,x[1])) for x in items)])
                offset+=128
                blocks+=1
                assert key not in acc
                acc[key]=byworld[None]
            a=as_dict(bk)
            dtime=int(a['ticks'][:,:D].sum())
            ttime=int(a['ticks'][:,D:].sum())
            paired=0 if clone else 2*num_u(m)*256
            checked=int(a['pre_equal'].sum())//2
            delta=float(abs(a['residual']).max())
            ticks_d+=dtime;ticks_t+=ttime;pairs+=paired;compared+=checked
            err=max(err,delta)
            weights=workload_A([job])
            rows['integrity.csv'].append([job['id'],name,n,m,clone,256*D,
                256*mat.shape[1],256*len(logical(m,clone)),weights['nominal_ticks'],dtime,ttime,paired,checked,
                int(a['unsent_pos'].sum()),int(a['unsent_neg'].sum()),delta])
        if verify:assert not f.read(1)
    if not verify:(root/'world_scores.bin').chmod(0o444)
    data=acc
    for key,x in data.items():
        name,n,m,clone,cond,env=key
        assert len(x)==1
        qn=1 if cond=='Seen' else num_u(m)
        rows['outcomes.csv'].append([*key,'panel',*summarize(x.mean(0),len(x),qn)])
    panel=Panel(data)
    rows['contrasts.csv']=list(panel.contrasts())
    w=workload_A(selected)
    assert ticks_d==w['demonstration_ticks'] and ticks_t<=w['query_ticks']
    audit=dict(work=w,actual_demo_ticks=ticks_d,actual_test_ticks=ticks_t,
               actual_ticks=ticks_d+ticks_t,world_score_blocks=blocks,world_score_records=offset,
               physical_pairs=pairs,pre_chemistry_steps_checked=compared,max_energy_residual=err)
    extra,summary=cov.result()
    rows.update(extra)
    audit['coverage']=summary
    return panel,audit,rows


"""Post-demo state verification is independent of the prediction made from arrival order."""
import numpy as np
from layout import LOADS,SCALE,SIZES,DEMOS,num_u,branches
from worlds import dictionary

MEASURES=('FirstChoice_pre','P0','SurvRecov','K_neg','K_total_delivered','K_all_first_mass','AUC_K',
          'R_test','neg_0','neg_1','neg_2','neg_4','neg_8','neg_16','all_15','all_16','all_18','all_20','all_24','all_32')
CHANGE=('FirstChoice_pre','P0','SurvRecov','K_neg','K_total_delivered','K_all_first_mass','AUC_K','R_test')
GROUPS=('Both_Covered','Newly_Covered','Neither_Covered','Low_Only_Covered')
COV_COLUMNS={
    'memory.csv':('id','N','clone','M','w','r','condition','occupied','distinct_decoded','unknown','duplicate',
                  'planned_first_distinct','actual_by_cell','same_set','same_order','max_key_error'),
    'coverage_queries.csv':('id','N','M','w','r','q','anchor','target','rank_anchor','rank_target',
        'anchor_planned','target_planned','anchor_observed','target_observed','same','choice_changed',
        'NoDemo_FirstChoice_pre','NoDemo_P0','NoDemo_K_neg')+MEASURES,
    'coverage.csv':('N','M','basis','anchor_stored','target_stored','count','denominator','weight_pct',
                    'choice_changed_pct','NoDemo_P0','delta_P0','delta_P0_contribution')+MEASURES,
    'intersections.csv':('M','N_hi','N_lo','basis','intersection','count','denominator','weight_pct',
        'changed_choice_pct')+tuple(f'{label}_{v}' for v in CHANGE for label in ('hi','lo','diff','contribution')),
    'coverage_pairs.csv':('M','N_hi','N_lo','w','r','q','target','planned_intersection','state_intersection',
                         'hi_P0','lo_P0','hi_K_neg','lo_K_neg','hi_FirstChoice_pre','lo_FirstChoice_pre')}

def avg(x):
    return float(np.mean(x)) if len(x) else 'NA'

class Coverage:
    def __init__(self,maps):
        self.rows={k:[] for k in COV_COLUMNS}
        self.maps=maps
        f4=dictionary()
        self.axes={m:np.stack([f4[z['load'][str(m)]['axis_ids']]@np.array(z['Q']).T for z in maps]) for m in LOADS}
        self.cells={}
        self.mismatch=self.changed=self.missing=self.disagreements=self.order_mismatch=0
    def add(self,job,states,physical,metrics):
        m,n,clone,real=job['M'],job['N'],job['clone'],job['n_cells']
        Q=num_u(m)
        branch=branches(m,clone)
        A=self.axes[m].repeat(2,axis=0)
        actual=np.zeros((256,m),bool)
        planned=actual.copy()
        rank=np.zeros((256,m),np.int64)
        target=np.empty((256,Q),np.int64)
        anchor=np.empty((256,1),np.int64)
        for d in range(states.shape[1]):
            z=states[:,d].reshape(256,real,10)
            busy=z[:,:,5]>.5
            diff=z[:,:,None,:4]-A[:,None,:,:]
            inv=z[:,:,None,:4]+A[:,None,:,:]
            dist=np.minimum(np.abs(diff).sum(3),np.abs(inv).sum(3))
            err=dist.min(axis=2)
            decode=np.where(busy,np.where(err<=.45,dist.argmin(axis=2),-2),-1)
            for h in range(256):
                w=h//2
                x=self.maps[w]['load'][str(m)]
                prior=x['full' if d>=3 else 'limited']['first_distinct']
                expect=[] if d==1 else prior[:real]
                ids=decode[h].tolist()
                active=[j for j in ids if j!=-1]
                stored=[j for j in active if j>=0]
                unique=sorted(set(stored))
                agree=len(active)==len(unique) and sorted(expect)==unique
                ordered=active==expect
                emax=float(err[h,busy[h]].max()) if active else 0.
                self.rows['memory.csv'].append([job['id'],n,clone,m,w,1-2*(h%2),DEMOS[d],len(active),
                    len(unique),active.count(-2),len(stored)-len(unique),'|'.join(map(str,expect)),
                    '|'.join(map(str,ids)),int(agree),int(ordered),emax])
                if d==0 and not clone:
                    planned[h,expect]=True
                    actual[h,unique]=True
                    anchor[h]=x['anchor']
                    target[h]=x['query_ids'][1:]
                    rank[h,prior]=np.arange(1,m+1)
                    self.mismatch+=int(not agree)
                    self.order_mismatch+=int(not ordered)
        if clone:return
        def scored(d):
            return physical[:,[branch.index((d,q,1)) for q in range(1,Q+1)]].reshape(256*Q,len(metrics))
        main,none=scored(0),scored(1)
        a=np.broadcast_to(anchor,target.shape)
        def gather(x,ids):return np.take_along_axis(x,ids,1).reshape(-1)
        pa,pj,oa,oj=gather(planned,a),gather(planned,target),gather(actual,a),gather(actual,target)
        ar,jr=gather(rank,a),gather(rank,target)
        assert np.array_equal(pa,ar<=n) and np.array_equal(pj,jr<=n)
        def col(arr,key):return arr[:,metrics.index(key)]
        v={k:col(main,k) for k in MEASURES}
        base={k:col(none,k) for k in ('FirstChoice_pre','P0','K_neg')}
        fc=col(main,'FirstChoice_pre')-col(main,'wrong')
        bc=col(none,'FirstChoice_pre')-col(none,'wrong')
        changed=fc!=bc
        joint=pa&pj
        self.disagreements+=int(np.count_nonzero((pa!=oa)|(pj!=oj)))
        self.changed+=int(np.count_nonzero(changed&~joint))
        self.missing+=int(np.count_nonzero((fc==0)|(bc==0)))
        T=256*Q
        for i in range(T):
            h,j=divmod(i,Q)
            self.rows['coverage_queries.csv'].append([job['id'],n,m,h//2,1-2*(h%2),j+1,a[h,j],target[h,j],ar[i],jr[i],
                int(pa[i]),int(pj[i]),int(oa[i]),int(oj[i]),int(pa[i]==oa[i] and pj[i]==oj[i]),int(changed[i]),
                base['FirstChoice_pre'][i],base['P0'][i],base['K_neg'][i],*(v[key][i] for key in MEASURES)])
        self.cells[m,n]=(pa&pj,oa&oj,v,fc,target.reshape(-1))
        for label,aa,jj in [('first_N',pa,pj),('observed_X',oa,oj)]:
            for i,j in ((0,0),(0,1),(1,0),(1,1)):
                mask=(aa==i)&(jj==j)
                delta=(v['P0']-base['P0'])[mask]
                self.rows['coverage.csv'].append([n,m,label,i,j,len(delta),T,len(delta)*100/T,avg(100*changed[mask]),
                    avg(base['P0'][mask]),avg(delta),delta.sum()/T,*(avg(v[k][mask]) for k in MEASURES)])
    def result(self):
        count_low=[0,0]
        if self.cells:
            for m,h,l in SCALE:
                Q=num_u(m)
                top,low=self.cells[m,h],self.cells[m,l]
                assert np.array_equal(top[4],low[4])
                T=len(top[0])
                classes=[]
                for z,label in enumerate(('first_N','observed_X')):
                    a,b=top[z],low[z]
                    masks=(a&b,a&~b,~a&~b,~a&b)
                    count_low[z]+=int(masks[3].sum())
                    assert (np.stack(masks).sum(0)==1).all()
                    classes.append(np.stack(masks).argmax(0))
                    for idx,mask in enumerate(masks):
                        items=[]
                        for key in CHANGE:
                            x,y=top[2][key][mask],low[2][key][mask]
                            items.extend((avg(x),avg(y),avg(x-y),float((x-y).sum()/T)))
                        self.rows['intersections.csv'].append([m,h,l,label,GROUPS[idx],int(mask.sum()),T,mask.sum()*100/T,
                            avg(100*(top[3][mask]!=low[3][mask])),*items])
                for i in range(T):
                    row,j=divmod(i,Q)
                    self.rows['coverage_pairs.csv'].append([m,h,l,row//2,1-2*(row%2),j+1,top[4][i],
                         GROUPS[classes[0][i]],GROUPS[classes[1][i]],*(k[2][key][i] for key in
                          ('P0','K_neg','FirstChoice_pre') for k in (top,low))])
        return self.rows,dict(limited_memory_checks=len(self.cells)*256,stored_set_mismatches=self.mismatch,
            storage_order_mismatches=self.order_mismatch,unseen_queries=len(self.rows['coverage_queries.csv']),
            query_strata_disagreements=self.disagreements,changed_choice_without_planned_joint_coverage=self.changed,
            missing_first_choice_in_either_arm=self.missing,low_only_planned=count_low[0],low_only_actual=count_low[1])


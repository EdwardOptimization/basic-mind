"""Read-only diagnostics on sealed native trajectories. Missing arms stay missing."""
import runtime
import csv,json
from pathlib import Path
import numpy as np
from pipeline import arms,fields,loadgenes,dump,check
from dynamics import spectrum
metrics=['waypoint_pass_50Hz','waypoint_mm_s_50Hz','Hex12_pass_50Hz','cos6_50Hz',
         'ATP_active_50Hz','sum_p2_50Hz','sigma2_50Hz','remodel_late_50Hz',
         'waypoint_pass_5Hz','waypoint_mm_s_5Hz','Hex12_pass_5Hz','blind_td_share_5Hz']
contrasts=['BasalATP','SparseTrain','Interaction','B-A','D-C','C-A','D-B','D-A',
           'A-A_NoPlastic','B-B_NoPlastic','C_5Hz-C_5Hz_NoPlastic','D_5Hz-D_5Hz_NoPlastic']
windows=dict(birth=(0,20),storm=(20,40),pre=(50,60),wake=(60,70),adapt=(70,300),
             early_adapt=(70,150),late_adapt=(220,300),repair=(300,330))
widths=[8,8,8,6,12]
masks=[10,160,0,40,170]
def differences(x, m):
    dense=m.endswith('_50Hz')
    den=5 if m.startswith('waypoint_pass') else 1
    if den>1:x=np.rint(x*den).astype(int)
    a,b,c,d,u,v=x[:6] if dense else x[6:]
    ds=[((b+d)-(a+c))/2,((c+d)-(a+b))/2,((d-c)-(b-a))/2,b-a,d-c,c-a,d-b,d-a]
    ds+=([a-u,b-v,None,None] if dense else [None,None,c-u,d-v])
    return [None if q is None else q/den for q in ds]
def exact(d):
    d = d[d != 0]
    x = np.abs(d)
    ranks = 1 + (x[:, None] < x).sum(0) + (x[:, None] <= x).sum(0)
    # rank doubled = 1 + #strictly smaller + #no larger
    w = int(ranks[d > 0].sum())
    v = int(ranks.sum()) - w
    freq = np.array([1], dtype=np.int64)
    for r in ranks:
        freq = np.pad(freq, (0, r)) + np.pad(freq, (r, 0))
    return (
        len(d),
        w / 2,
        v / 2,
        min(1.0, float(2 * freq[: min(v, w) + 1].sum() / 2 ** len(d))),
    )


def holm(seed):
    rows=[]
    for m in metrics:
        for k,d in zip(contrasts,differences(seed[m.rsplit('_',1)[0]],m)):
            if d is None:
                rows.append(dict(metric=m,contrast=k,status='missing_same_frequency_control',
                     n=0,nonzero='',mean_delta='',median_delta='',Wplus='',Wminus='',p_exact='',holm_input=1.))
            else:
                n,w,v,p=exact(d)
                rows.append(dict(metric=m,contrast=k,status='tested',n=32,nonzero=n,mean_delta=d.mean(),
                     median_delta=np.median(d),Wplus=w,Wminus=v,p_exact=p,holm_input=p))
    assert len(rows)==144 and sum(r['n']==32 for r in rows)==120
    adj=0.
    for j,r in enumerate(sorted(rows,key=lambda r:r['holm_input'])):
        adj=min(1.,max(adj,(144-j)*r['holm_input']))
        r.update(p_holm=adj if r['n'] else '',reject=int(adj<=.05) if r['n'] else '')
    return rows

def ratio(x,y):
    return float(x/y) if y else None

def tables(rec,P):
    V=lambda j:rec[...,j].mean(-1)
    six=P[...,:42].reshape(12,32,5,6,7)
    vals=dict(waypoint_pass=P[...,45],waypoint_mm_s=P[...,42],cos6=six[...,3].mean(-1),
              hit6=six[...,6].mean(-1),ATP_active=V(19)-.70,sum_p2=V(8),sigma2=V(7),
              remodel_late=rec[...,220:300,22].mean(-1),blind_td_share=V(49)/V(20),
              blind_mod_share=V(51)/V(50),atp_total=V(19),col=V(21),remodel=V(22),dither=V(24),
              p_max=V(9),sigma=V(43),action2=V(52),norm_V=V(23),abs_V=V(48),abs_td=V(20),
              abs_mod=V(50),injured_mm_s=P[...,95],repaired_mm_s=P[...,96],upright=V(3),
              forward_cos=P[...,52],stop_mm_s=P[...,70],reverse_cos=P[...,66])
    seed={k:x.mean(-1) for k,x in vals.items()}
    seed.update(Hex12_pass=P[:,:,4,45],Hex12_mm_s=P[:,:,4,42])
    assert all(np.isfinite(x).all() for x in seed.values())
    rows={k:[] for k in ['paired_seeds','atp_xray','w_dq_xray','sparse_td_xray','by_arena']}
    rows['paired_holm']=holm(seed)
    summary={}
    genes=loadgenes()
    for a,name in enumerate(arms):
        hz=50 if a<6 else 5
        label=dict(group=name,hz=hz)
        for s in range(32):
            rows['paired_seeds'].append(dict(**label,seed=8101+s,**{k:x[a,s] for k,x in seed.items()}))
        for f,field in enumerate(fields):
            rows['by_arena'].append(dict(**label,arena=field,**{k:x[a,:,f].mean() for k,x in vals.items()}))
        z=summary[name]={k:float(x[a].mean()) for k,x in seed.items()}
        b=2*np.tanh(.5*genes['ABCD'.index(name[0])].astype('d'))
        gate=lambda u:.5+.5*np.tanh(u)
        z.update(trace=.48+.51*gate(.64+b[34]),lr=.002+.148*gate(b[68]),gamma=.96*gate(b[69]),
                 beta=.18+3.9*gate(b[46]),blind_td_pooled=ratio(V(49)[a].sum(),V(20)[a].sum()),
                 blind_mod_pooled=ratio(V(51)[a].sum(),V(50)[a].sum()))
        r=rec[a]
        z['wake_ratio']=ratio(r[:,:,60:70,7].mean(),r[:,:,50:60,7].mean())
        z['late_early_remodel']=ratio(z['remodel_late'],r[:,:,70:150,22].mean())
        for win,(lo,hi) in windows.items():
            m=r[:,:,lo:hi].mean((0,1,2))
            rows['atp_xray'].append(dict(**label,window=win,start=lo,end=hi,ATP_total=m[19],ATP_active=m[19]-.7,
                 atp_col=m[21],atp_remodel=m[22],atp_dither=m[24],remodel_x40=40*m[22],dither_x12=12*m[24],
                 sum_p2=m[8],p_max=m[9],sigma=m[43],sigma2=m[7],action2=m[52],SNR=ratio(m[52],m[7]),
                 wake_ratio=z['wake_ratio'],late_early_remodel=z['late_early_remodel'] if z['late_early_remodel']!=None else ''))
            for f,(n,mask) in enumerate(zip(widths,masks)):
                for cut in [False,True]:
                    joints=[j for j in range(n) if bool(mask>>j&1)==cut]
                    if not joints:continue
                    w=r[:,f,lo:hi,29:29+n][:,:,joints]
                    rows['w_dq_xray'].append(dict(**label,window=win,arena=fields[f],
                        cohort='severed' if cut else 'live',currently_severed=int(cut and 60<=lo<300),
                        joints=len(joints),mean=w.mean(),mean_abs=abs(w).mean(),rms=np.sqrt(np.mean(w*w)),
                        end=w[:,-1].mean(),end_abs=abs(w[:,-1]).mean()))
    for name,z in summary.items():
        i=name[0]
        for metric in ['waypoint_pass','waypoint_mm_s','Hex12_pass','cos6']:
            z['retention_'+metric]=ratio(summary[i+'-5Hz'][metric],summary[i][metric]) if 'Plastic' not in name else None
        row=dict(group=name,hz=50 if arms.index(name)<6 else 5)
        for k in ['trace','lr','gamma','norm_V','abs_V','abs_td','abs_mod','blind_td_share','blind_mod_share',
                  'blind_td_pooled','blind_mod_pooled']+[k for k in z if k.startswith('retention')]:
            row[k]='' if z[k] is None else z[k]
        rows['sparse_td_xray'].append(row)
    return rows,dict(groups=summary,holm=dict(family=144,tested=120,missing=24,alpha=.05,
                       rejections=sum(r['reject']==1 for r in rows['paired_holm'])),eigen=spectrum())

if __name__=='__main__':
    check('initial','sources','training','native','frozen','champion','stage2','measured')
    tab,s=tables(np.load('tmp/records.npy'),np.load('raw/blind.npz')['probe'])
    for name,records in tab.items():
        with open('results/'+name+'.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
    dump('results/summary.json',s)
    dump('results/micro_rnn_spectrum.json',s['eigen'])

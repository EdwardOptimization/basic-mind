"""Blind accounting and the single predeclared 213-hypothesis family."""
import math, json, csv
from pathlib import Path
from pin import dump, OUT
from records import *
def write(file,rows):
    with open(file,'w',newline='') as f:
        t=csv.DictWriter(f,list(rows[0]));t.writeheader();t.writerows(rows)
def exact(v):
    # Coefficients of prod(1+x^abs(d_i)), packed in fields that cannot overflow.
    vals=[int(a) for a in v if a]
    goal=sum(i for i in vals if i>0)
    bits=len(vals)+1
    coefficients=1
    for i in vals:coefficients+=coefficients<<(abs(i)*bits)
    tail=(coefficients>>(bits*goal))%((1<<bits)-1)
    return tail/(1<<len(vals)) if vals else 1.
def bootstrap(key):
    return np.random.default_rng(key).integers(N,size=(20000,N),dtype='i4')
def streak(y):
    totals=y.solved.sum(0)
    for r in range(2,33):
        if totals[r-2:r+1].min()>=154:return r+1,float(y.ticks_total[:,r].mean())
    return None,None

def pairs(data,domain,j):
    changes=[]
    def add(name,k,v,den=1):
        assert np.all(v==np.rint(v))
        changes.append((name,k,v.astype(np.int64),den))
    def target(y):
        return {'safe_rounds':y.solved.sum(1),'survive':y.live[:,-1],'energy':y.energy[:,-1]}
    main=target(data[4])
    for a,y in enumerate(data):
        if a==4:continue
        for k,t in target(y).items():add(ARMS[a],k,main[k]-t)
        add(ARMS[a],'breaks_saved',y.broken[:,-1]-data[4].broken[:,-1])
    add('B256_last8_minus_first8','safe_rounds',data[4].solved[:,-8:].sum(1)-data[4].solved[:,:8].sum(1))
    for group,ii in [('B',range(5)),('A',range(5,9))]:
        log=np.array([round(math.log2(CAPS[a])) for a in ii])
        w=len(ii)*log-log.sum()
        for k in main:
            numerator=w@np.stack([target(data[a])[k] for a in ii])
            add(group+'_log2_slope',k,numerator,int(w@log))
    assert len(changes)==71
    vals=np.array([t[2] for t in changes]).T.astype(float)
    idx=bootstrap(77230+j)
    weights=np.zeros((20000,N),np.int16)
    np.add.at(weights,(np.arange(len(idx))[:,None],idx),1)
    boots=weights.astype(float)@vals/N
    bounds=np.quantile(boots,[.025,.975],axis=0)
    mobile=np.array([c[1]=='energy' for c in changes])
    energy=vals[:,mobile].copy()
    rng=np.random.default_rng(645220+j);hits=np.zeros(energy.shape[1],np.int64)
    for _ in range(25):
        mask=rng.integers(2,size=(4000,N),dtype=np.int8)*2-1
        hits+=np.sum(mask.astype(float)@energy>=energy.sum(0),axis=0)
    pmc=iter((hits+1)/100001.)
    out=[]
    for i,(name,k,v,d) in enumerate(changes):
        p=float(next(pmc)) if mobile[i] else exact(v)
        out.append(dict(domain=domain,contrast=name,metric=k,mean=v.mean()/d,
            wins=int((v>0).sum()),ties=int((v==0).sum()),losses=int((v<0).sum()),
            lo95=bounds[0,i]/d,hi95=bounds[1,i]/d,method='MC100k+1' if mobile[i] else 'exact',p=p))
    return out
def holm(tests):
    last=0.
    for i,r in enumerate(sorted(tests,key=lambda t:t['p'])):
        q=min(1.,max(last,r['p']*(len(tests)-i)))
        r.update(rank=i+1,holm=q,passed=q<.05)
        last=q

def switch(output):
    q=np.loadtxt(OUT/'balanced.csv',delimiter=',',skiprows=1).reshape(3,256,2,2,8,8)
    assert np.all(q[...,2]==np.arange(2)[:,None,None])
    rows=[]
    for k,shape in enumerate(('5/2','13/3','23/5')):
        inds=bootstrap(655430+438+k)
        for epoch in range(2):
            block=q[k,:,:,epoch]
            def avg(arm,column,part):
                b=block[:,arm,part]
                return (b[:,:,column]/(1024*b[:,:,7])).mean(1)
            a=avg(0,5,slice(2));b=avg(0,5,slice(-2,None));c=avg(1,5,slice(-2,None));d=avg(0,6,slice(-2,None))
            bounds=[np.quantile(v[inds].mean(1),.05/18) for v in [b-a,b-c,b-d]]
            rows.append(dict(shape=shape,epoch=epoch,early=a.mean(),late=b.mean(),off=c.mean(),same_history_cue_gap=(b-d).mean(),
                         lower_time=bounds[0],lower_off=bounds[1],lower_gap=bounds[2],consistent=bool(min(bounds)>0)))
    write(output/'directions.csv',rows)
    return sum(r['consistent'] for r in rows)
def physical(y):
    # Each fork is at an achieved goal and has at least one remaining control tick.
    broken=y.active*y.broken
    cross=y.passes>0
    first=y.first_hit
    earlier=cross&(broken>0)&(y.after_hit>0)
    m=y.neutral_fork>0
    change=m&(broken>0)&(y.neutral_broken==0)
    late=m&(broken==0)&(y.neutral_broken>0)
    return dict(overloaded=int(broken.sum()),crossing_lives=int(cross.any(1).sum()),crossing_rounds=int(cross.sum()),
                overloaded_no_goal_this_round=int(broken[~cross].sum()),same_tick=int(broken[cross&(y.after_hit==0)].sum()),
                later_in_round=int(earlier.sum()),lead_flux_positive=int((y.lead_flux[earlier]>0).sum()),
                lead_force_below_half_limit=int((y.lead_force[earlier]<y.limit_value[earlier]/2).sum()),
                median_ticks_post_hit=None if not earlier.any() else float(np.median(y.after_hit[earlier])),
                neutral_forks=int(m.sum()),factual_breaks=int(broken[m].sum()),neutral_breaks=int(y.neutral_broken[m].sum()),
                breaks_avoided=int(change.sum()),new_breaks=int(late.sum()),both_broke=int(broken[m&(y.neutral_broken>0)].sum()),
                neither_broke=int(((broken==0)&m&(y.neutral_broken==0)).sum()))
def extras(y,steps):
    eligible=y.active==1
    broken=(y.broken*y.active).astype(bool)
    total=y.issued.sum()
    paid=y.rent.sum()
    # No feedback or simulated survival extension in this price decomposition.
    ins=int((y.blocks+5*y.joins).sum())
    cell=int((3*y.cell_time+320*y.divisions).sum())
    assert paid==ins+cell
    energy_before_termination=131072+np.cumsum(y.foods-y.consumed,axis=1)
    unchanged=131072+np.cumsum(y.foods-y.consumed+y.rent,axis=1)
    dry=(y.starved*y.active).astype(bool)
    assert (energy_before_termination[dry]<=0).all()
    keep=steps
    active_q=[0,1,4,8,16,24,32]
    return dict(edges_paid=int(ins),cell_paid=int(cell),synthesis=int(320*y.divisions.sum()+5*y.joins.sum()),
        maintenance=int(3*y.cell_time.sum()+y.blocks.sum()),rent=int(paid),external_flux=int(y.foods.sum()),base=int(8*total),
        effort=int(y.effort.sum()),depleted=int(dry.sum()),depleted_positive_at_zero_tissue_price=int((unchanged[dry]>0).sum()),
        full_input_ever=int((y.max_inputs.max(1)==y.inputs[:,0]).sum()),full_output_ever=int((y.used_axes.max(1)==y.outputs[:,0]).sum()),
        input_median=float(np.median(y.max_inputs.max(1))),reaches_second_unit=int((y.max_units.max(1)>1).sum()),
        allzero_cmd_fraction=float(1-y['nonzero'].sum()/total),risk_set=[int(y.active[:,i].sum()) for i in active_q],
        peak_ratio_median_on_break=float(np.median(y.peak[broken]/y.limit_value[broken])),
        median_t_break=float(np.median(y.ticks_total[broken])),
        per_round_active=[int(k) for k in y.active.sum(0)],
        fracture_substeps=[int((y.timing==i).sum()) for i in range(1,5)],
        positive_drive_fraction=float((keep.drive>0).mean()),mean_signed_drive=float(keep.drive.mean()),
        before_after_switch=[dict(active=int(y.active[:,i].sum()),passes=int(y.solved[:,i].sum()),fractures=int(broken[:,i].sum()),
                    commands=int(y.issued[:,i].sum()),drive=float(keep.drive[keep.trial==i].mean()) if y.active[:,i].any() else None)
            for i in (15,16)])

def analyze(output):
    output=Path(output);output.mkdir(exist_ok=True)
    x,z,w=load()
    sanity=validate(x,z,w)
    write(output/'binary_layout.csv',[dict(file=label,field=key,offset=dtype.fields[key][1],dtype=dtype[key].str)
        for label,dtype in [('panel',DT),('telemetry',ST)] for key in dtype.names])
    allpairs=[];totals=[];tissue=[];curves=[];diagnoses={};ratio={};passed=[];scratch_pass=[]
    individual=[];pressure=[]
    for j,dom in enumerate(DOM):
        data=[x[j,:,i] for i in range(16)]+[z[j,:,0]]
        allpairs+=pairs(data,dom,j)
        reached,budget=streak(data[4])
        rat={}
        for i in [14,15]:
            r,b=streak(data[i]);ok=bool(reached and r)
            rat[ARMS[i]]=dict(rounds=r,commands=b,round_ratio=r/reached if ok else None,
                step_ratio=b/budget if ok else None,passed=bool(ok and r>=2*reached and b>=2*budget),
                status='exact' if ok else ('comparison_censored' if reached else 'main_not_reliable'),
                lower_rounds_if_censored=33/reached if reached and not r else None)
        passed.extend([dom] if all(v['passed'] for v in rat.values()) else [])
        scratch_pass.extend([dom] if rat['Scratch-Learner']['passed'] else [])
        ratio[dom]=dict(rounds=reached,commands=budget,comparisons=rat)
        for i,y in enumerate(data):
            name=ARMS[i]
            r,b=streak(y)
            end=y[:,-1]
            n=y.solved.sum(0);peak=int(n.max())
            hits=y.solved.any(1)
            totals.append(dict(domain=dom,arm=name,cap=CAPS[i],safe_rounds=int(n.sum()),ever=int(hits.sum()),
                broke_after_success=int(end.broken[hits].sum()),broke=int(end.broken.sum()),starved=int(end.starved.sum()),
                survive=int(end.live.sum()),first=int(n[0]),eighth=int(n[4]),quarter=int(n[8]),half=int(n[16]),last=int(n[-1]),
                best=peak,best_round=int(n.argmax()+1),best3=int(np.lib.stride_tricks.sliding_window_view(n,3).min(1).max()),
                reached=r,steps_to_reach=b,commands=int(y.issued.sum()),physics=int(y.integrated.sum()),
                final_E=end.energy.mean(),net_E=end.energy.mean()-131072,surplus=np.maximum(0,end.energy-131072).mean(),
                divisions=int(y.divisions.sum()),deaths=int(y.losses.sum()),rent_per_command=y.rent.sum()/y.issued.sum()))
            for t in range(33):
                curves.append(dict(domain=dom,arm=name,round=t+1,active=int(y.active[:,t].sum()),passed=int(n[t]),
                    alive=int(y.live[:,t].sum()),broken=int(y.broken[:,t].sum()),starved=int(y.starved[:,t].sum()),
                    mean_ticks=y.ticks_total[:,t].mean(),mean_energy=y.energy[:,t].mean(),mean_N=y.N[:,t].mean()))
            for k in range(N):
                a=y[k]
                individual.append(dict(domain=dom,uid=int(a.uid[0]),arm=name,safe=int(a.solved.sum()),ever=int(hits[k]),
                    crosses=int((a.passes>0).sum()),broken=int(end.broken[k]),starved=int(end.starved[k]),alive=int(end.live[k]),
                    ticks=int(end.ticks_total[k]),final_E=int(end.energy[k]),divisions=int(a.divisions.sum()),
                    last_N=int(a.N[int(a.active.sum())-1])))
            if i>=15:continue
            t=y.peak_n.argmax(1);idx=np.arange(N)
            p=y[idx,t];final=y[idx,y.active.sum(1).astype(int)-1]
            for tag,n0,e0 in [('first_peak',p.peak_n,p.peak_edges),('last_observed',final.N,final.edges)]:
                occ=88+48*n0+12*e0
                dyn=16*n0+5*e0+7
                payload=2*(16*n0+5*e0)+20
                tissue.append(dict(domain=dom,arm=name,when=tag,dividing=int(y.divisions.any(1).sum()),
                    peak_cap=int(CAPS[i]),N_mean=n0.mean(),N_max=int(n0.max()),N_median=np.median(n0),
                    N_active=y.cell_time.sum()/y.issued.sum(),N_2112=y.cell_time.sum()/(256*2112),
                    edges_mean=e0.mean(),max_units_mean=y.max_units.max(1).mean(),mean_occupied_bytes=occ.mean(),
                    occupied_ratio=occ.mean()/80,dynamic_byte_ratio=payload.mean()/80,scalar_ratio=dyn.mean()/80,
                    max_scalar_ratio=dyn.max()/80,bytes_ge100=int((occ>=8000).sum()),dynamic_bytes_ge100=int((payload>=8000).sum()),
                    scalar_ge100=int((dyn>=8000).sum()),synapses_only=(5*e0).mean()/80))
        q=w[w.world.astype(int)//1000000==81+j]
        diagnoses[dom]=dict(economics=extras(data[4],q))
        if j<2:
            y=data[4]
            diagnoses[dom]['mechanics']=physical(y)
            for k,t in zip(*np.where((y.broken*y.active+y.neutral_fork)>0)):
                a=y[k,t]
                pressure.append(dict(domain=dom,uid=int(a.uid),round=t+1,first_hit=int(a.first_hit),issued=int(a.issued),
                    limit=a.limit_value,peak=a.peak,terminal_break=int(a.broken),lead_peak=a.lead_force,lead_flux=a.lead_flux,
                    after_ticks=int(a.after_hit),shutoff=int(a.neutral_fork),cf_break=int(a.neutral_broken),
                    cf_peak=a.neutral_peak,cf_substeps=int(a.neutral_ticks)))
    assert len(allpairs)==213
    holm(allpairs)
    for name,table in [('tests',allpairs),('outcomes',totals),('development',tissue),('curves',curves),
                       ('individual',individual),('neutral_forks',pressure)]:write(output/(name+'.csv'),table)
    dump(output/'diagnosis.json',diagnoses)
    facts=dict(sample_halving=ratio,halving_domains=passed,scratch_only=scratch_pass,
               criterion_7_2=len(passed)>=2,tests=len(allpairs),holm_pass=sum(r['passed'] for r in allpairs),
               bench_pass=switch(output),**sanity)
    dump(output/'graduation.json',facts)
    return facts
if __name__=='__main__':print(analyze(OUT/'score'))

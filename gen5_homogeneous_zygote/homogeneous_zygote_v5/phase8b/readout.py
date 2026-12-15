"""Pure accounting on immutable assay records. No controller or simulator calls."""
import json, csv, math, re, hashlib
from pathlib import Path
import numpy as np
from pin import SRC, OUT, sha, dump

N, LAPS = 256, 33
HERE=OUT/"assay"
ARM=["Evolved-G","Unicellular-Clamp","Unicell-Evo","NoDiff-Clamp","Plasticity-Off","Random-G","Scratch-Learner"]
SHAPES=[(16,3),(14,2),(19,4),(4,1)]
TIMES=(0,4,8,16,32)
DOMS=["H1","H2","H3","pasture"]
COLS=("domain_id uid arm round_id inputs outputs active live broken starved solved issued integrated "
      "consumed foods rent energy joins drops divisions losses N edges internal receptors effectors peak "
      "impulse passes taps level max_level limit_value delayin delayout participation relative_entropy "
      "adult_bytes adult_values cell_payload edge_payload plastic_moves ticks_total concentration effort "
      "temp_flux rewired cue openness work cell_time link_time").split()+[f'half{i}' for i in range(8)]
LAYOUT=np.dtype([(s,"<f8") for s in COLS]+[("sha","V32")])


def write_csv(dest,rows):
    with open(dest,"w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def records(path=HERE/"panel.bin"):
    text=(SRC/"examine.cpp").read_text()
    columns=re.search("enum Col .(.+?)half0",text,re.S)[1].replace("\n","").replace(" ","").strip(",").split(",")
    assert columns==COLS[:-8] and LAYOUT.itemsize==512
    disk=np.fromfile(path,LAYOUT)
    assert disk.size==N*22*LAPS
    assert np.isfinite(disk.view("<f8").reshape(-1,64)[:,:60]).all()
    panels=[]
    start=0
    for j in range(4):
        arms=7 if j<3 else 1
        x=disk[start:start+N*arms*LAPS].reshape(N,arms,LAPS).view(np.recarray)
        panels.append(x);start+=x.size
        assert np.all(x.domain_id==j)
        assert np.all(x.uid==81000000+j*1000000+np.arange(N)[:,None,None])
        assert np.all(x.arm==np.arange(arms)[None,:,None]) and np.all(x.round_id==np.arange(LAPS))
        assert np.all((x.inputs==SHAPES[j][0])&(x.outputs==SHAPES[j][1]))
        assert np.all(x.active[:,:,0]==1) and np.array_equal(x.active[:,:,1:],x.live[:,:,:-1])
        assert np.all(x.live+x.broken+x.starved==1) and np.all(x.solved<=x.live)
        assert np.all(np.isin(x.solved,[0.,1.])) and np.all(np.diff(x.broken,axis=-1)>=0)
        assert np.all(np.diff(x.starved,axis=-1)>=0)
        assert np.all(x.issued[x.live==1]==64) and np.all(x.issued[x.active==0]==0)
        assert np.all(x.issued[x.active==1]>=1) and np.all(x.issued<=64)
        assert np.array_equal(x.ticks_total,np.cumsum(x.issued,axis=2))
        assert np.all((x.energy>0)==x.live)
        assert np.all(x.consumed==x.rent+8*x.issued+x.effort)
        assert np.all(x.energy[x.live==1]==(131072+np.cumsum(x.foods-x.consumed,axis=2))[x.live==1])
        assert np.array_equal(x.edges,x.receptors+x.effectors+x.internal)
        pop=x[:,:min(6,arms),:]
        assert np.array_equal(pop.edges,np.cumsum(pop.joins-pop.drops,axis=2)*pop.active)
        assert np.array_equal(pop.N,(1+np.cumsum(pop.divisions-pop.losses,axis=2))*pop.active)
        assert np.array_equal(pop.rent,3*pop.cell_time+pop.link_time+320*pop.divisions+20*pop.joins)
        assert np.array_equal(pop.adult_bytes,(pop.N+pop.edges*2)*64)
        assert np.array_equal(pop.adult_values*4,pop.adult_bytes)
        assert np.all((pop.N>=pop.active)&(pop.N<=8))
        if arms>1:
            assert np.all(pop[:,1:3].N==pop[:,1:3].active)
            assert not pop[:,4].plastic_moves.sum()
            assert np.all((x.peak>x.limit_value)==((x.broken==1)&(x.active==1)))
        if j<2:
            assert np.all(x.taps[x.solved==1]>0)
            lo=(3,4)[j]
            assert np.all(x.integrated>=x.issued*lo-3) and np.all(x.integrated<=x.issued*4)
            if j==0:assert np.all(x.delayin==x.active) and np.all(x.delayout==x.active)
        if j==2:assert np.array_equal(x.rewired,x.active*(x.round_id>=16))
    return panels


def exact(difference):
    # For integer outcomes, strip zeros and count all 2^n sign assignments by convolution.
    vals=[int(x) for x in difference if x!=0]
    target=sum(v for v in vals if v>0)
    ways=[1]
    for v in vals:
        k=abs(v);old=ways;ways=old+[0]*k
        for j,x in enumerate(old):ways[j+k]+=x
    assert sum(ways)==2**len(vals)
    return sum(ways[target:])/2**len(vals)


def holm(ps):
    result=[None]*len(ps); floor=0.
    for rank,i in enumerate(sorted(range(len(ps)),key=ps.__getitem__)):
        floor=max(floor,min(1.,ps[i]*(len(ps)-rank)))
        result[i]=floor
    return result


def bootstrap(dom):
    rng=np.random.Generator(np.random.PCG64(655430+dom))
    return rng.integers(N,size=(20000,N),dtype=np.int32)


def interval(d,ix,alpha=.05):
    sample=d[ix].mean(1)
    lo,hi=np.quantile(sample,[alpha/2,1-alpha/2])
    return float(lo),float(hi)


def tests(panels):
    output=[]
    for j,x in enumerate(panels[:3]):
        ix=bootstrap(j)
        pairs=[("solved_sum",ARM[a], x[:,0].solved.sum(1)-x[:,a].solved.sum(1))
               for a in range(1,7)]
        pairs.append(("late8_minus_early8","same",x[:,0,-8:].solved.sum(1)-x[:,0,:8].solved.sum(1)))
        pairs.extend([("breaks_saved",ARM[a],x[:,a,-1].broken-x[:,0,-1].broken) for a in range(1,7)])
        for name,arm,d in pairs:
            lo,hi=interval(d,ix)
            output.append(dict(domain=DOMS[j],metric=name,against=arm,n=N,win=int((d>0).sum()),
                               loss=int((d<0).sum()),tie=int((d==0).sum()),difference=int(d.sum()),
                               mean=float(d.mean()),ci95_low=lo,ci95_high=hi,p=exact(d)))
    assert len(output)==39
    for r,q in zip(output,holm([r['p'] for r in output])):
        r.update(p_holm=q,significant=q<.05)
    return output


def reliable(y):
    counts=y.solved.sum(0)
    for r in range(2,LAPS):
        if min(counts[r-2:r+1])>=math.ceil(.60*N):
            return (r+1,float(y[:,r].ticks_total.mean()))
    return (None,None)


def equal_arms(t,a):
    same=[]
    for name in LAYOUT.names:
        if name!='arm' and t[:,0][name].tobytes()!=t[:,a][name].tobytes():same.append(name)
    return not same


def shape(rows):
    if not rows.size:
        return dict(observations=0)
    tau=np.stack([rows[f"half{k}"] for k in range(8)],axis=1)
    valid=tau[tau>0]
    assert valid.size==int(rows.N.sum())
    maxmin=tau.max(1)/np.where(tau>0,tau,np.inf).min(1)
    q=np.quantile(valid,[.05,.25,.50,.75,.95])
    return dict(observations=int(len(rows)),cell_episodes=int(valid.size),
                avg_cells=float(rows.N.mean()),max_cells=int(rows.N.max()),multi=int((rows.N>1).sum()),
                avg_bundles=float(rows.edges.mean()),avg_internal=float(rows.internal.mean()),
                avg_scalar_synapses=float(16*rows.edges.mean()),avg_effectors=float(rows.effectors.mean()),
                motor_entropy_nats=float(rows.participation.mean()),motor_entropy_norm=float(rows.relative_entropy.mean()),
                motor_absent=int((rows.openness==0).sum()),within_life_max_median=float(np.median(maxmin)),
                within_life_max_q95=float(np.quantile(maxmin,.95)),
                tau_q05=float(q[0]),tau_q25=float(q[1]),tau_q50=float(q[2]),tau_q75=float(q[3]),tau_q95=float(q[4]),
                bytes=float(rows.adult_bytes.mean()),min_bytes=int(rows.adult_bytes.min()),
                bytes_per_dna=float(rows.adult_bytes.mean()/16),synapse_bytes_per_dna=float(rows.edge_payload.mean()/16),
                states_per_parameter=float(rows.adult_values.mean()/32),synaptic_states_per_parameter=float(rows.edge_payload.mean()/128),
                over100bytes=int((rows.adult_bytes>=1600).sum()),over100scalars=int((rows.adult_values>=3200).sum()))


def scoreboards(panels):
    curves=[];summaries=[];domain_ratios={};microscope={}
    for j,x in enumerate(panels):
        dom=DOMS[j]
        for a in range(x.shape[1]):
            y=x[:,a]; end=y[:,-1]; record=y.solved.sum(0)
            hits=(y.solved.sum(1)>0); survives=end.live==1
            r,steps=reliable(y)
            last=y[np.arange(N),y.active.sum(1).astype(int)-1]
            data=shape(y[y.live==1]) if a!=6 else None
            for t in range(LAPS):
                cur=y[:,t]; alive=cur.live==1
                curves.append(dict(domain=dom,arm=ARM[a],completed_prior=t,childhood_fraction=t/32,
                                   births=N,active=int(cur.active.sum()),surviving=int(alive.sum()),
                                   passed=int(record[t]),rate=float(record[t]/N),
                                   conditional=float(record[t]/alive.sum()) if alive.sum() else None,
                                   cumulative_broken=int(cur.broken.sum()),exhausted=int(cur.starved.sum()),
                                   actual_commands=int(cur.ticks_total.sum()),nominal_commands=(t+1)*64*N,
                                   cells=float(cur.N[alive].mean()) if a!=6 and alive.sum() else None,
                                   edges=float(cur.edges[alive].mean()) if a!=6 and alive.sum() else None,
                                   internal=float(cur.internal[alive].mean()) if a!=6 and alive.sum() else None))
            if a!=6:
                microscope[f"{dom}/{ARM[a]}"]=dict(surviving_endpoint=shape(end[survives]),
                    last_observed=shape(last),alive_rounds=data,at_budget={str(t):shape(y[:,t][y[:,t].live==1]) for t in TIMES})
            summaries.append(dict(domain=dom,arm=ARM[a],first=int(record[0]),eighth=int(record[4]),quarter=int(record[8]),
                                  half=int(record[16]),full=int(record[32]),best=int(record.max()),best_lap=int(record.argmax()+1),
                                  attained=r,mean_commands_to_attain=steps,ever=int(hits.sum()),
                                  broken_after_pass=int(np.sum(hits & (end.broken==1))),
                                  ever_and_survive=int((hits&survives).sum()),passed_rounds=int(record.sum()),
                                  early8=int(record[:8].sum()),late8=int(record[-8:].sum()),number_scored=N*LAPS,
                                  broke=int(end.broken.sum()),starved=int(end.starved.sum()),intact=int(end.live.sum()),
                                  first_break=int(y[:,0].broken.sum()),issued=int(y.issued.sum()),physics_steps=int(y.integrated.sum()),
                                  total_divisions=int(y.divisions.sum()),total_deaths=int(y.losses.sum()),
                                  mean_rent_per_command=float(y.rent.sum()/y.issued.sum()),equal_to_main=equal_arms(x,a)))
        if j<3:
            grown,budget=reliable(x[:,0]);ratios={}
            for a in (5,6):
                ref,refb=reliable(x[:,a])
                exact_ratio=bool(grown and ref)
                ratios[ARM[a]]=dict(known=exact_ratio,reference_round=ref,reference_steps=refb,
                    round_ratio=ref/grown if exact_ratio else None,step_ratio=refb/budget if exact_ratio else None,
                    round_lower_if_censored=LAPS/grown if grown and not ref else None,
                    status="exact" if exact_ratio else ("reference_censored" if grown else "main_not_reliable"),
                    passed=bool(exact_ratio and ref>=2*grown and refb>=2*budget))
            domain_ratios[dom]=dict(grown_round=grown,grown_steps=budget,comparisons=ratios,
                                    passed=all(r['passed'] for r in ratios.values()))
    return summaries,curves,microscope,domain_ratios


def calibration(path=HERE/'socket.csv'):
    z=np.loadtxt(path,delimiter=',',skiprows=1).reshape(3,N,2,2,8,-1)
    assert np.all(z[:, :,1,:,:,8]==0)
    assert np.array_equal(z[:, :,0,0,0,1],85000000+np.arange(3)[:,None]*10000+np.arange(N)[None,:])
    assert np.all(z[:,:,:,:, :,3]==np.arange(2)[None,None,None,:,None])
    x=z[...,5]/(1024*z[...,6])
    output=[]
    for i,dim in enumerate(["5/2","13/3","23/5"]):
        ix=bootstrap(100+i)
        for k in range(2):
            early=x[i,:,0,k,:2].mean(1)
            late=x[i,:,0,k,-2:].mean(1)
            ctrl=x[i,:,1,k,-2:].mean(1)
            lo=[float(np.quantile(d[ix].mean(1),.05/12)) for d in [late-early,late-ctrl]]
            output.append(dict(shape=dim,rewire=k,early=float(early.mean()),late=float(late.mean()),
                               frozen=float(ctrl.mean()),delta_lower=lo[0],plastic_lower=lo[1],
                               updated=int(z[i,:,0,k,:,8].sum()),opportunities=int(z[i,:,0,k,:,7].sum()),
                               passed=min(lo)>0))
    return output


def replay_check():
    audits=[json.loads((HERE/(label+".json")).read_text()) for label in ("primary","replay1","replay2")]
    for i,w in enumerate(audits):
        assert w["records"]==audits[0]["records"] and w["workers"]==16
        assert "MuJoCo 4.0.0 workers 16" in w["runs"][0]["stdout"]
        for name,x in w["records"].items():
            assert (HERE/name).stat().st_size==x["bytes"] and sha(HERE/name)==x["sha256"]
        if i:assert w['runs'][0]['started']>audits[i-1]['runs'][1]['finished']
    pids=[w["runs"][0]["pid"] for w in audits];assert len(set(pids))==3
    return dict(processes=pids,independent_replays=2,workers_each=16,records=audits[0]["records"],
                binary64_fields=60*22*33*256,trajectory_slots=22*33*256,byte_mismatch=0)


def compute(dest):
    dest.mkdir(exist_ok=True)
    panels=records()
    summary,curve,forms,ratios=scoreboards(panels)
    family=tests(panels)
    sockets=calibration()
    for name,vals in [("outcomes",summary),("curves",curve),("holm",family),("sockets",sockets)]:
        write_csv(dest/(name+".csv"),vals)
    passed=[k for k,v in ratios.items() if v["passed"]]
    live_stats=[forms[k+"/Evolved-G"]["surviving_endpoint"] for k in DOMS[:3]]
    facts=dict(sample_halving=ratios,halving_domains=passed,criterion_7_2=len(passed)>=2,
               calibrated_sockets=all(c["passed"] for c in sockets),
               active_adult_synapse_bytes_100x=all(v.get('synapse_bytes_per_dna',0)>=100 for v in live_stats),
               adult_dynamic_scalars_100x=all(v.get('states_per_parameter',0)>=100 for v in live_stats),
               any_main_division=any(r["total_divisions"]>0 for r in summary if r["arm"]==ARM[0]),
               paired_rejections=sum(s["significant"] for s in family),family_size=len(family),
               evaluated_steps=int(sum(r["issued"] for r in summary if r["domain"]!="pasture")),
               substeps_mujoco=int(sum(r["physics_steps"] for r in summary if r["domain"] in ("H1","H2"))))
    dump(dest/'decision.json',facts)
    dump(dest/'microscope.json',forms)
    dump(dest/'replay.json',replay_check())
    return facts


if __name__=="__main__":
    print(json.dumps(compute(OUT/"score"),indent=2))

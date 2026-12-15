"""Descriptive, post-unblinding diagnostics on existing ledgers only."""
import json, csv, hashlib
import numpy as np
from pathlib import Path
from readout import records, DOMS, ARM, TIMES, write_csv, N
from pin import OUT, dump
from pedigree import SEL, read_files, unpack


def proportion(x):return float(np.mean(x))
def median(x):return float(np.median(x)) if x.size else None
def summed(x):return int(np.sum(x))


def evolution(sitebooks):
    stats=[];all_alleles=[];champions=[]
    race=json.loads((SEL/'GENOMES.json').read_text())
    for gen in range(128):
        for u,line in enumerate(("Evolved-G","Unicell-Evo")):
            pop=np.stack([b["pop"][gen,u] for b in sitebooks])
            count=np.stack([b["totals"][gen,u] for b in sitebooks])
            index=np.argsort(-count[:,:,0],axis=1,kind="stable")
            def read(sel):
                panel=count[sel].reshape(-1,12)
                molecular=unpack(pop[sel].reshape(-1,16))-8
                return dict(rows=len(panel),r_per_birth=proportion(panel[:,0])/64,mean_last_cells=proportion(panel[:,6])/64,
                            divided_candidates=summed(panel[:,4]>0),mean_divisions=proportion(panel[:,4])/64,
                            breaks=proportion(panel[:,2])/64,starved=proportion(panel[:,3])/64,
                            rent_per_tick=summed(panel[:,9])/summed(panel[:,1]),
                            initial_zero_weights=proportion(molecular[:,17]==-8),
                            gate_min_input=proportion(molecular[:,5]==-8),
                            gain_at_max=proportion(molecular[:,16]==7))
            for label,k in [("all",96),("parent_pool",20),("elite",4)]:
                selected=(np.arange(len(sitebooks))[:,None],index[:,:k])
                stats.append(dict(line=line,generation=gen,terrain=0 if gen<24 else 1 if gen<64 else 2,
                                  cohort=label,**read(selected)))
            for i,b in enumerate(sitebooks):
                weights=unpack(b["pop"][gen,u,index[i,:1]])[0]-8
                all_alleles.append(dict(generation=gen,island=i,arm=line,
                                    **{str(k):int(v) for k,v in enumerate(weights)}))
    for u,lab in enumerate((ARM[0], ARM[2])):
        for k,rec in enumerate(race["runoff_ledger"][u]):
            world=k//4
            genotype=sitebooks[world]["pop"][-1,u,race['candidate_rows'][u][k]]
            champions.append(dict(line=lab,candidate=k,site=world,row=race['candidate_rows'][u][k],R=rec[0],
                issued=rec[1],breaks=rec[2],starved=rec[3],splits=rec[4],lost=rec[5],end_cells=rec[6],
                end_links=rec[7],tax=rec[9],dna=genotype.tobytes().hex()))
    return stats,all_alleles,champions


def diagnostics(dest):
    stats,alleles,champions=evolution(read_files()[0])
    write_csv(dest/"selection.csv",stats)
    write_csv(dest/"founders.csv",alleles)
    write_csv(dest/"runoff.csv",champions)
    panels=records()
    details=[];morphs=[]
    result={}
    for k,p in enumerate(panels):
        for arm in range(p.shape[1]):
            y=p[:,arm]
            broken=y.broken[:,-1]==1
            bad=np.where(broken,y.broken.argmax(1)+1,0)
            passed=y.solved.sum(1)>0
            hit=np.where(passed,y.solved.argmax(1)+1,0)
            event=(y.passes>0)
            seen_goal=event.any(axis=1)
            fresh=y.broken*y.active
            at_stop=(fresh==1)&event
            prior_hit=(np.cumsum(y.solved,axis=1)-y.solved)>0
            exposure=y.issued.sum()
            loss=y.peak[y.broken*y.active==1]
            slit=y.limit_value[y.broken*y.active==1]
            worst=np.max(np.divide(y.peak,y.limit_value,out=np.zeros_like(y.peak),where=y.limit_value>0),axis=1)
            group=dict(domain=DOMS[k],arm=ARM[arm],first_success_median_if_solved=median(hit[passed]),
                       first_break_median_if_broken=median(bad[broken]),
                       worlds_crossed=int(seen_goal.sum()),worlds_crossed_without_safe_round=int((seen_goal&~passed).sum()),
                       break_on_first_cross_tick=int((at_stop&(y.passes==1)).sum()),
                       break_later_than_cross_tick=int((at_stop&(y.passes>1)).sum()),
                       break_later_without_cross=int((~event&(fresh==1)&prior_hit).sum()),
                       gap_to_break_median=median((bad-hit)[passed&broken]),
                       broke_up_to_192=summed((bad>0)&(bad<=3)),broke_beyond_192=summed(bad>3),
                       no_prior_success_broke=summed(broken&~passed),sum_survival_rounds=summed(y.live),
                       peak_ratio_median_if_broken=median(loss/slit) if k<3 else None,
                       mean_command_cost=float(y.effort.sum()/exposure),
                       last8_avg_command_cost=float(y.effort[:,-8:].sum()/max(1,y.issued[:,-8:].sum())),
                       never_touch=summed(y.taps.sum(1)==0) if k<2 else None,
                       bill_per_command=float(y.rent.sum()/exposure),late_count=summed(y.solved[:,17:]),
                       pre_rewire_4=summed(y.solved[:,12:16]),post_rewire_4=summed(y.solved[:,16:20]),
                       last_4=summed(y.solved[:,-4:]),pre_rewire_survival=summed(y.live[:,15]),
                       late_intact=summed(y.live[:,-1]))
            details.append(group)
            if arm==6:continue
            for stop in TIMES+(-1,):
                if stop==-1:
                    z=y[np.arange(N),y.active.sum(1).astype(int)-1]
                else:
                    z=y[:,stop][y.live[:,stop]==1]
                cells=np.stack([z[f'half{i}'] for i in range(8)],1)
                for world,rr,ls in zip(z.uid,z,cells):
                    for cell in np.nonzero(ls)[0]:
                        morphs.append(dict(domain=DOMS[k],arm=ARM[arm],budget=stop,uid=int(world),
                                       cycle=int(rr['round_id'])+1,bundle_count=int(rr['edges']),
                                       population=int(rr['N']),alive=int(rr['live']),index=int(cell),tau=float(ls[cell]),
                                       projection_entropy=float(rr['participation'])))
            if arm==0:
                pre=y.broken*y.active
                result[DOMS[k]]=dict(
                    maximum_gate_tau=float(np.log(.5)/np.log1p(-1/256)),
                    median_realized_age=median(y.issued.sum(1)),max_realized_age=int(y.issued.sum(1).max()),
                    trace_matches={ARM[z]:int(np.all(p[:,z].sha==y.sha,axis=1).sum()) for z in range(p.shape[1])},
                    median_broken_peak=median(loss),median_broken_limit=median(slit),
                    break_ratio_max=float(worst.max()),last_observed_clock_at_max=summed(
                        y[np.arange(N),y.active.sum(1).astype(int)-1].half0>177.0),
                    total_mitoses=summed(y.divisions),mean_entropy=proportion(y.participation),
                    birth_ever_had_motor_absent=summed(((y.openness==0)&(y.active==1)).any(axis=1)),
                    burst_after_success=summed((bad-hit==1)&passed&broken),
                    loss_in_round_with_goal=summed((pre>0)&(y.passes>0)),
                    issued_ticks=int(exposure),regime_at_birth_direction_count=[summed(y.cue[:,0]==s) for s in [-1,1]])
    write_csv(dest/"lifetime.csv",details)
    write_csv(dest/"cells.csv",morphs)
    dna={}
    for name in ['G.bin','Unicell.bin']:
        d=(SEL/name).read_bytes()
        dna[name]={'hex':d.hex(),'nibbles':(unpack(np.frombuffer(d,np.uint8))-8).flatten().tolist()}
    doc=dict(programs=dna,conditional_measures=result,
             note="Observational diagnostics only; not used for selection or primary tests.")
    dump(dest/"diagnosis.json",doc)
    return doc


if __name__=="__main__":
    diagnostics(OUT/'score')

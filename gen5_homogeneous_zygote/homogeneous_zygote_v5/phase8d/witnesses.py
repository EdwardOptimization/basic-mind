"""Explanatory only. Replay NO plant, no controller. Read frozen records."""
import numpy as np
from records import load,DOM,ARMS
from scoring import write
from pin import dump,OUT

def mix(a):
    a&=0xffffffff
    a=(a^(a>>16))*0x7feb352d&0xffffffff
    a=(a^(a>>15))*0x846ca68b&0xffffffff
    return a^(a>>16)

def wire(key):
    # Reconstruct only the passive output plugs from plants.hpp's Dice stream.
    # Input lead assignments and plant physics are never passed to any subject.
    state=mix(key^0xa613822)
    def draw():
        nonlocal state
        state=mix(state+0x758f38c3)
        return state
    def span(a,b):return a+(b-a)*(draw()/4294967296.)
    def cable(n,bias):
        c=[]
        for i in range(n):
            k=draw()%(i+1)
            c.append(None)
            if k!=i:c[i]=c[k]
            c[k]=(i,(draw()&1)*2-1,span(-bias,bias),span(.84,1.14))
        return c
    _=draw()%3; delay=draw()%4+1
    lead=[]
    for _ in range(2):
        cable(19,.081);lead.append(cable(4,.045))
    return lead,delay

def route(data,t):
    seq=[]
    assert len(t)>0
    for i in range(256):
        uid=83000000+i
        plugs,delay=wire(uid)
        q=t[np.searchsorted(t.world,uid):np.searchsorted(t.world,uid+1)]
        assert data.delayout[i,0]==delay
        cmd=np.stack([q['cmd'+str(k)] for k in range(4)],axis=1)
        out=np.stack([q['out'+str(k)] for k in range(4)],axis=1)
        predicted=np.zeros_like(out);other=np.zeros_like(out)
        valid=q.tick>=delay
        for epoch,bus in enumerate(plugs):
            for k,(source,sg,bias,gain) in enumerate(bus):
                ctrl=np.clip(sg*gain*np.roll(cmd[:,source]/1024.,delay)+bias,-1.,1.)
                on=(q.trial>=16)==epoch
                predicted[on&valid,k]=ctrl[on&valid]
                other[~on&valid,k]=ctrl[~on&valid]
        assert np.array_equal(predicted,out)
        if data.active[i,16]:
            k=(q.trial==16)&valid
            prev=(q.trial==15)&valid
            assert prev.any()
            def avg(v):return float(v.mean()) if len(v) else None
            seq.append(dict(uid=uid,pre_alive=int(data.live[i,15]),post_alive=int(data.live[i,16]),
                       pre_safe=int(data.solved[i,15]),post_safe=int(data.solved[i,16]),
                       pre_drive=avg(q.drive[prev]),post_drive=avg(q.drive[k]),n=int(k.sum()),
                       same_queue_rms=np.sqrt(avg((out[k]-other[k])**2)) if k.any() else None,
                       reversed=int(((out[k]*other[k]).sum(1)<0).sum())))
    return seq
def audit(folder):
    x,z,w=load()
    facts={};fees=[];lags=[]
    for j,dom in enumerate(DOM):
        y=x[j,:,4];past=z[j,:,0];q=w[w.world.astype(int)//1000000==81+j]
        idx=(q.world.astype(int)%1000000)*33+q.trial.astype(int)
        # The action at t is projected before the developmental step.
        alive=q.world[1:]==q.world[:-1]
        muscle=np.r_[1,np.where(alive,q.terminals[:-1],1)]
        floor=int(y.outputs[0,0])
        dil=2*muscle<floor
        early=q.fractured>0
        facts[dom]=f=dict(active_ticks_below_dimensional_ceiling=int(dil.sum()),
            total=int(q.size),fractures_below_dimensional_ceiling=int((early&dil).sum()),
            total_fractures=int(early.sum()),first_round_breaks=int(y.broken[:,0].sum()),
            ever_hit=int(y.passes.any(1).sum()),old_ever_hit=int(past.passes.any(1).sum()),
            ever_safe=int(y.solved.any(1).sum()),old_ever_safe=int(past.solved.any(1).sum()),
            never_reached_and_broke=int((~y.passes.any(1)&(y.broken[:,-1]==1)).sum()),
            reached_but_no_success=int((y.passes.any(1)&~y.solved.any(1)).sum()),
            old_reached_no_success=int((past.passes.any(1)&~past.solved.any(1)).sum()),
            triggered_before_last_substep=int((early&(q.actual_sub<y.due_substeps.ravel()[idx])).sum()))
        f.update(safe_overlap_8b=int((y.solved.any(1)&past.solved.any(1)).sum()),
                 first_ever_starved_after_safe=int(y.starved[y.solved.any(1),-1].sum()))
        if j==2:
            s=route(y,q)
            write(folder/'rewire.csv',s)
            f.update(reached_switch=len(s),n_queues=sum(a['n'] for a in s),
                    opposing_vectors=sum(a['reversed'] for a in s),rms=float(np.sqrt(sum((a['same_queue_rms'] or 0.)**2*a['n'] for a in s)/sum(a['n'] for a in s))),
                    pre16_pass=sum(a['pre_safe'] for a in s),post17_pass=sum(a['post_safe'] for a in s),
                    pre16_drive=np.mean([a['pre_drive'] for a in s]),post17_drive=np.mean([a['post_drive'] for a in s if a['n']]),
                    post17_live=sum(a['post_alive'] for a in s),reached18=int(y.active[:,17].sum()),
                    latest_round=int(np.where(y.active)[1].max()+1),pre17_broke=int(y.broken[:,15].sum()),pre17_starve=int(y.starved[:,15].sum()))
        else:
            after=(y.hits_end>0)&(y.after_hit>0)
            f.update(lead_zero=int((y.lead_force[after]==0).sum()),
                lead_peak_median=float(np.median(y.lead_force[after])),
                fracture_peak_median=float(np.median(y.peak[after])),
                lead_gt90_percent=int((y.lead_force[after]>.9*y.limit_value[after]).sum()),
                median_limit=float(np.median(y.limit_value[after])))
            queued=after&(y.after_hit<=y.delayout)
            assert np.all(y.neutral_broken[queued]==1)
            assert np.array_equal(y.neutral_fork>0,(y.first_hit>0)&(y.hits_end==0)&(y.first_hit<64)|after)
            assert np.all(y.neutral_ticks[queued]==(y.after_hit[queued]-1)*y.due_substeps[queued]+y.timing[queued])
            f.update(already_queued=int(queued.sum()),later_than_delay=int((after&~queued).sum()),
                     persisted_past_delay=int(y.neutral_broken[after&~queued].sum()),
                     overload_below_half_and_positive=int((after&(y.lead_force<.5*y.limit_value)&(y.lead_flux>0)).sum()),
                     median_crossing_speed=float(np.median(q.speed[(q.goal==1)&(q.tick+1==y.first_hit.ravel()[idx])])),
                     old_same_round_after_hit=int((past.passes.astype(bool)&past.broken.astype(bool)).sum()))
            for delta in range(1,5):
                a=after&(y.delayout==delta)
                if a.any():
                    lags.append(dict(domain=dom,delay=delta,breaks=int(a.sum()),queued=int((a&queued).sum()),
                                     prevented=int((a&(y.neutral_broken==0)).sum()),both=int(y.neutral_broken[a].sum())))
        for a in range(15):
            v=x[j,:,a]
            net=(v.foods-v.consumed).sum(1)
            debit=v.rent.sum(1);native=v.native_bill.sum(1)*(131072/41000)
            credit=131072+net+debit-native;dry=v.starved[:,-1]==1
            fees.append(dict(domain=dom,arm=ARMS[a],external_per_birth=v.foods.sum()/256,
                  paid_per_birth=debit.mean(),native_repriced_per_birth=native.mean(),
                  actuator_per_birth=v.effort.sum()/256,basal_per_birth=v.issued.sum()*8/256,
                  starved=int(dry.sum()),positive_repriced_at_actual_starvation=int((credit[dry]>0).sum()),
                  median_repriced_balance_if_starved=float(np.median(credit[dry])) if dry.any() else None))
    dump(folder/'boundaries.json',facts)
    write(folder/'delay.csv',lags)
    write(folder/'price_sensitivity.csv',fees)
    return facts
if __name__=='__main__':print(audit(OUT/'score'))

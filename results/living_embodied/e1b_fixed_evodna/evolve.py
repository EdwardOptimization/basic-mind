from isolate import guard
guard()
import time, csv, hashlib
from pathlib import Path
from sim import decode, weather, prefixes, margins, schedule, run, np, lib, ct
from policy import *

def main():
    root=Path("raw/generations")
    assert not any(root.iterdir())
    lib.bench.restype=ct.c_double
    print('native bench',lib.bench(),'workers',lib.workers(),flush=True)
    start=time.monotonic()
    bank=prefixes()
    np.save('raw/prefix.npy',bank)
    ctx={k:weather(schedule(k)[0],9250) for k in range(1,17)}
    state=init()
    rng=np.random.default_rng(683501)
    archive=[]
    with open('results/evolution.csv','x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('gen lives feasible min_loss best_fit center_margin elapsed'.split())
        for gen in range(1,GEN+1):
            seeds,cfg=schedule(gen)
            eps=propose(rng)
            dna=decode(state[0]+state[2]*eps)
            pre=margins(dna,bank)
            a=run(dna,seeds,training=True,cfg=cfg,data=ctx[(gen-1)%16+1])
            order,loss,fit=ranking(a,pre)
            state=advance(state,eps,order)
            center,vel,sd=state
            assert center.dtype==np.float32 and np.linalg.norm(vel)>0
            d=decode(center)
            cm=margins(d,bank)[0]
            np.savez(root/f'{gen:03}.npz',seeds=seeds,cfg=cfg,epsilon=eps,dna=dna,
                     metrics=a,prefix=pre,order=order,loss=loss,fit=fit,center=center,
                     velocity=vel,sd=sd,center_prefix=cm)
            if loss.min()==0: archive.append(dna[order[0]])
            if gen%4==0: archive.append(d)
            row=[gen,192*gen,int((loss==0).sum()),loss.min(),fit[order[0]],cm[:,:2].max(),time.monotonic()-start]
            writer.writerow(row)
            f.flush()
            if gen%10==0 or gen==1: print(*row,flush=True)
    candidates=np.stack(archive)
    arena=weather(TRAIN,16500)
    def test(cfg):
        return np.concatenate([run(candidates[i:i+9],TRAIN,cfg=cfg,data=arena)
                               for i in range(0,len(candidates),9)])
    print('tournament',len(candidates),flush=True)
    front=test(None)
    mix=test(mixed())
    pre=margins(candidates,bank)
    order,loss,fit=tournament(front,mix,pre)
    j=order[0]
    np.savez('raw/tournament.npz',dna=candidates,front=front,mix=mix,prefix=pre,
             order=order,loss=loss,fit=fit,chosen=j)
    assert loss[j]==0
    np.savez('raw/candidate.npz',dna=candidates[j])
    print('chosen',j,fit[j],time.monotonic()-start,flush=True)
if __name__=='__main__': main()

"""Surrogate-assisted vectorized GPU evolution with independent CPU MuJoCo lives."""
import os, multiprocessing as mp, time, sys, json
import numpy as np
from interface import Motor,dopamine
from rig import create,TRAIN,invert,BAD

def evaluate(args):
    g,mode,seed,length=args
    assert seed in TRAIN
    q=create(seed,True)
    brain=Motor(g,mode,seed)
    o=q.obs(); v=0.; value=0.; distance=0.; right=-1.; injured=0.
    # Separate training worlds. Short intact window followed by one random challenge.
    challenge=np.random.default_rng(1300+seed)
    flip=challenge.random()<.5
    dead=tuple(challenge.choice(8,size=2,replace=False).tolist())
    for i in range(length+250):
        if i==length:
            if flip:invert(q)
            o=q.obs()
        a=brain.act(o,v)
        old=float(o[24])
        o,speed,_=q.step(a*q.sign,dead if i>=length and not flip else (),audit=False)
        up=float(o[24])
        v=dopamine(mode,old,up,speed)
        if i<length:
            value+=speed+.15*(up-1)
            distance+=speed
        elif flip:right=max(right,up)
        else:injured+=speed+.15*(up-1)
    return [1000*(value/length+.22*injured/250+.2*(right+1)),1000*distance/length,right,1000*injured/250]

def breed(pool,mode,K=12,pop=24):
    import torch
    assert torch.cuda.get_device_name(0).endswith('5080')
    dev='cuda'
    torch.manual_seed(9218+mode)
    torch.use_deterministic_algorithms(True)
    def normal(*size):return torch.randn(size,device=dev)
    def tensor(a):return torch.as_tensor(a,device=dev,dtype=torch.float32)
    def score(g,seeds,n):
        x=g.cpu().numpy()
        r=pool.map(evaluate,[(v,mode,s,n) for v in x for s in seeds],chunksize=1)
        return tensor(np.array(r).reshape(len(g),len(seeds),4))
    def sim(a,b):
        return torch.exp(-torch.cdist(a,b).square()/32)
    path='raw/evo%d_'%mode
    parents=normal(pop,40)*.65
    archive=[]; outcomes=[]; curve=[]; best=[]; scores=[]; validation=[]
    for gen in range(K+1):
        t=time.time()
        if gen:
            # 32768 recombinant offspring per round. Common-environment labels, RBF
            # kernel ridge prediction + uncertainty, greedily penalize similar siblings.
            X=torch.cat(archive); Y=torch.cat(outcomes)
            elite=X[Y.topk(10).indices]
            u=elite[torch.randint(10,(32768,),device=dev)]
            v=elite[torch.randint(10,(32768,),device=dev)]
            p=torch.rand(32768,1,device=dev)*.65
            cand=((1-p)*u+p*v+normal(32768,40)*(.12+.55*torch.rand(32768,1,device=dev))*(1-.42*gen/K)).clamp(-3.5,3.5)
            L=torch.linalg.cholesky(sim(X,X)+.18*torch.eye(len(X),device=dev))
            S=sim(X,cand)
            alpha=torch.linalg.solve_triangular(L,S,upper=False)
            beta=torch.linalg.solve_triangular(L,((Y-Y.mean())/(Y.std()+1e-5))[:,None],upper=False)
            acq=(beta.T@alpha)[0]+(1-alpha.square().sum(0)).clamp_min(0).sqrt()*.75
            selected=[]
            for j in range(pop-4):
                winner=cand[acq.argmax()]
                selected.append(winner)
                acq=acq-3*torch.exp(-(cand-winner).square().sum(1)/8)
            parents=torch.cat([torch.stack(selected),cand[:3],elite[0:1]])
        perf=score(parents,TRAIN[:6],1000)
        fit=perf[:,:,0].mean(1)
        # Last individual on subsequent rounds is an intact elite, keep once in archive.
        archive.append(parents[:pop-int(gen>0)])
        outcomes.append(fit[:pop-int(gen>0)])
        scores.append(perf.cpu().numpy())
        champ=parents[fit.argmax()][None]
        val=score(champ,TRAIN[6:],1750)[0].cpu().numpy()
        validation.append(val)
        best.append(champ[0].cpu().numpy())
        row=[gen,float(fit.mean()),float(fit.max()),float(val[:,0].mean()),float(val[:,1].mean()),float(val[:,2].max()),time.time()-t]
        curve.append(row);print(mode,*[round(x,4) for x in row],flush=True)
        np.savez(path+'archive.npz',genomes=torch.cat(archive).cpu().numpy(),fitness=torch.cat(outcomes).cpu().numpy(),training=scores,validation=validation,champions=best)
        np.savetxt('results/curve%d.csv'%mode,curve,delimiter=',',header='gen,train_mean,train_best,validation_fitness,validation_intact_mm_s,validation_max_up_challenge,wall_s',comments='')
    print('GPU',torch.cuda.get_device_name(),torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':
    with mp.get_context('spawn').Pool(12) as pool:
        for m in map(int,sys.argv[1:]):breed(pool,m)

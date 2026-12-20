import torch as t
import time,json,csv
from dna import step,N

D='cuda'
T=160
def life(seed,mode,p=None,opt=None):
    B=24 if opt else 32
    gen=t.Generator(device=D).manual_seed(seed)
    def rand(*shape):
        return t.randn(B,*shape,generator=gen,device=D)
    mask=(t.arange(6,device=D)<t.randint(2,7,(B,1,1),generator=gen,device=D)).float()
    scale=mask.sum((1,2))*12
    coupling=rand(6,6)*.035
    drift=rand(1,6).sign()*(.55+.15*rand(1,6).tanh())
    drive=2.4+.25*rand(1,6).tanh()
    x=rand(12,6)*.1*mask
    goals=rand(20,12,6).tanh()*.95*mask[:,None]
    noise=rand(T,12,6)*.018
    w=t.zeros(B,156,device=D,requires_grad=True)
    h=t.zeros(B,156,3,device=D)
    if mode=='adam':
        adam=t.optim.AdamW([w],lr=.065)
    if mode=='ecm':
        m,v,c=[t.full_like(w,z) for z in (0,0,.25)]
    metrics=[]
    for i in range(T):
        stage=i//40
        target=goals[:,i//8]
        one=t.ones_like(x[...,:1])
        pol,pred=w.view(B,2,13,6).unbind(1)
        a=(t.cat([.1*x,target,one],2)@pol).tanh()*mask
        u=-.5*a+.16 if stage==2 else a
        dx=.75*(-.95*x+drift+.12*x.sin()+x.tanh()@coupling+drive*u)+noise[:,i]*(10 if stage==1 else 1)
        dx=dx*mask
        y=x+dx
        estimate=(t.cat([x,a,one],2)@pred)*mask
        track=(y-target).square().sum((1,2))/scale
        prediction=(estimate-y).square().sum((1,2))/scale
        metrics.append(t.stack([track,prediction],1).detach())
        # Teacher is the realized next state. Treat it as a label,
        # retain derivative of its data in the outer graph.
        loss=(track+prediction).mean()
        if opt:
            block=loss if i%16==0 else block+loss
        if mode!='passive':
            ga,=t.autograd.grad(track.sum(),a,create_graph=bool(opt),retain_graph=True)
            gp,=t.autograd.grad(prediction.sum(),estimate,create_graph=bool(opt),retain_graph=True)
            g,=t.autograd.grad((a,estimate),w,(ga,gp),create_graph=bool(opt),retain_graph=bool(opt))
            if mode=='adam':
                w.grad=g
                adam.step()
            elif mode=='ecm':
                ecm(w,g,m,v,c,.012)
            else:
                w,h=step(p,w,g,h,(prediction[:,None]*10).tanh(),.07)
        x=y
        if opt and i%16==15:
            opt.zero_grad()
            block.backward()
            t.nn.utils.clip_grad_norm_([p],1.,error_if_nonfinite=True)
            opt.step()
        if not opt or i%16==15:
            x=x.detach()
            if mode=='dna':
                w=w.detach().requires_grad_()
                h=h.detach()
    return t.stack(metrics).reshape(4,40,B,2)



@t.no_grad()
def ecm(z, grad, m, v, c, lr, dissolved=False):
    m.lerp_(grad, 0.10)
    diff = grad - m
    v.lerp_(diff * diff, 0.08)
    snr = (m.square() / (v + 1e-12)).clamp_max_(5.0)
    # Shared maturity for gating. Only the effective stiffness enters the step.
    c.add_(((1 - c) - 0.8 * snr * c) / 300).clamp_(0.1, 1.0)
    effective = 0.1 if dissolved else c
    step = lr * m / (effective * (v.sqrt() + 1e-7))
    z.sub_(step.clamp_(-0.002, 0.002))
    return snr

def gate():
    data={}
    for key in ['passive','adam']:
        z=life(81101,key)
        data[key]=dict(mean=z.mean((1,2)).tolist(),late=z[:,-10:].mean((1,2)).tolist(),early=z[:,:10].mean((1,2)).tolist(),bodies=z.mean(1).tolist())
    print({k:v['mean'] for k,v in data.items()},flush=True)
    for j in range(2):
        assert data['adam']['mean'][0][j]<=.5*data['passive']['mean'][0][j]
        assert data['adam']['late'][2][j]<.7*min(data['passive']['late'][2][j],data['adam']['early'][2][j])
    data.update(status='PASS',seed=81101,timestamp=time.time())
    with open('results/arena_gate.json','w') as f: json.dump(data,f)
    
def train():
    start=time.time()
    t.manual_seed(703)
    p=t.nn.Parameter(t.randn(N,device=D)*.17)
    t.save(p.detach().cpu(),'raw/random_dna.pt')
    opt=t.optim.AdamW([p],lr=.012)
    best=float('inf')
    def eval32(mode):
        return life(81002,mode,p).mean((1,2)).sum(1)
    refs=[eval32(k).mean().item() for k in ['adam','ecm','dna']]
    with open('results/breeding_curve.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow('iteration,val,s1,s2,s3,s4,adam,ecm,random,reserved,seconds'.split(','))
        for i in range(26):
            if i: life(90000+i,'dna',p,opt)
            z=eval32('dna')
            val=z.mean().item()
            if val<best:
                best=val
                t.save(p.detach().cpu(),'raw/evolved_dna.pt')
            row=[10*i,val,*z.tolist(),*refs,t.cuda.max_memory_reserved(),time.time()-start]
            print(row,flush=True)
            writer.writerow(row)
            f.flush()
if __name__=='__main__':
    assert '5080' in t.cuda.get_device_name()
    t.cuda.set_per_process_memory_fraction(2.49*2**30/t.cuda.get_device_properties(0).total_memory)
    gate()
    train()

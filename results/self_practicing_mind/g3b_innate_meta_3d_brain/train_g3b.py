import multiprocessing as mp, time, csv
from brain import *
from envs_3d import *
B,T,L=4,1000,10
@torch.no_grad()
def rollout(args):
 weights,fast,it,w=args
 net=Brain(fast)
 net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
 n=6+2*(it%2)
 base=20000+it*24+w*B
 env=[Env(base+i,n,(base+i)%2==0,train=True) for i in range(B)]
 rng=np.random.default_rng(base)
 obs=[a.obs() for a in env]
 s=net.init(B,n)
 data=[]
 for t in range(T):
  x,g=[torch.from_numpy(np.stack(v)) for v in zip(*obs)]
  mu,std,ns,v=net(x,g,s)
  act=mu+std*torch.from_numpy(rng.standard_normal((B,n)).astype('f'))
  step=[a.step(u) for a,u in zip(env,act.tanh().numpy())]
  obs=[i[:2] for i in step]
  data.append((x,g,act,mu,std,v,torch.tensor([i[2] for i in step],dtype=torch.float32),*s))
  s=ns
 return [torch.stack(i).numpy() for i in zip(*data)]
def update(net,opt,rows):
 x,g,u,old,sd,v,r,*s=[torch.from_numpy(np.concatenate(a,axis=1)).cuda() for a in zip(*rows)]
 delta=r-v
 delta[:-1]+=.97*v[1:]
 adv=delta.cpu()
 for t in range(T-2,-1,-1):adv[t]+=.97*.93*adv[t+1]
 adv=adv.cuda()
 ret=v+adv
 adv=(adv-adv.mean())/(adv.std()+1e-6)
 def chunk(a):return a.reshape(T//L,L,-1,*a.shape[2:]).transpose(0,1).flatten(1,2)
 x,g,u,old,sd,ret,adv,*s=map(chunk,[x,g,u,old,sd,ret,adv,*s])
 for epoch in range(3):
  for idx in torch.randperm(x.size(1),device='cuda').chunk(6):
   state=[a[0,idx] for a in s]
   means=[]; scales=[]; values=[]
   for j in range(L):
    mu,std,state,val=net(x[j,idx],g[j,idx],state)
    scales.append(std); means.append(mu); values.append(val)
   scale=torch.stack(scales)
   ratio=((.5*((old[:,idx]-u[:,idx])/sd[:,idx]).square()-.5*((torch.stack(means)-u[:,idx])/scale).square()+(sd[:,idx]/scale).log()).sum(2)).exp()
   A=adv[:,idx]
   loss=-torch.minimum(A*ratio,A*ratio.clamp(.8,1.2)).mean()+.1*(torch.stack(values)-ret[:,idx]).square().mean()
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
 return r.mean().item()
if __name__=='__main__':
 import os
 assert not os.path.exists('frozen.json')
 with mp.get_context('fork').Pool(6) as pool,open('results/train_curve.csv','w') as out:
  torch.cuda.set_per_process_memory_fraction(2.49*2**30/torch.cuda.get_device_properties(0).total_memory)
  print('arm,iteration,dof,steps,mean_score,seconds,peak_reserved',file=out)
  for fast,name in [(True,'innate_fast'),(False,'no_fast_trace')]:
   torch.manual_seed(7201)
   net=Brain(fast)
   if fast:torch.save(net.state_dict(),'raw/random_brain.pt')
   net.cuda()
   opt=torch.optim.Adam(net.parameters(),lr=.002)
   for it in range(96):
    start=time.monotonic()
    weights={k:v.cpu().numpy() for k,v in net.state_dict().items()}
    rows=pool.map(rollout,[(weights,fast,it,w) for w in range(6)])
    score=update(net,opt,rows)
    peak=torch.cuda.max_memory_reserved()
    assert peak<=2.5*2**30 and np.isfinite(score)
    line=[name,it,6+it%2*2,24000*(it+1),score,time.monotonic()-start,peak]
    print(*line,sep=',',file=out,flush=True); print(*line,flush=True)
   torch.save(net.cpu().state_dict(),'raw/'+name+'.pt')

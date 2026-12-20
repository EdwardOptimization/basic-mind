from engine import *
import csv,time,json,torch
P,G,L=16,24,4
arms=('A','B','AB')
def fit(rows,upgrade):
 p=np.array([r['pure'] for r in rows])
 if np.mean([r['healthy'] for r in rows])<450 or any(r['updates'] or r['healthy_diff'] or r['storm'] or r['health_fall'] or r['silent_diff'] or (not r['fall'] and r['switch_ms']>200) for r in rows):return -10000.
 if not upgrade:return p.mean()
 h=np.array([r['survival_ticks']/12000 for r in rows])
 c=np.array([r['captures'] for r in rows])
 l=np.array([r['late'] for r in rows])
 v=(.55*p.clip(0)+.3*l.clip(0)+.15*c*2.4)
 a=h*100*np.log1p(v/100)
 return .8*a.mean()+.2*np.sort(a)[:max(1,len(a)//4)].mean()
def write(path,rows):
 with open(path,'w') as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def plan(g,arm):
 # Two front, one single, one diagonal in each candidate. Independent seed permutations for A0.
 rng=np.random.default_rng(91900+g)
 masks=[10,10,1<<(1+2*(g%4)),(130,40)[g%2]]
 ss=rng.permutation(np.arange(1,17))
 return [list(zip(ss[(np.arange(L)+(i if arm=='B' else 0))%16],masks)) for i in range(P)]
def evolve(a):
 upgrade=a!='B';dual=a!='A'
 rng=np.random.default_rng(8821)
 device='cuda'
 center=torch.zeros(D,device=device,dtype=torch.float64);velocity=center.clone()
 sigma=center+.8
 history=[];logs=[];gens=[];centers=[];vals=[];deviations=[]
 for g in range(G+1):
  mu=center.cpu().numpy().copy();centers.append(mu)
  valid=[(s,10,0,dual,mu) for s in range(17,25)]
  deviations.append(sigma.cpu().numpy().copy())
  if g<G:
   z=torch.tensor(rng.normal(size=(P//2,D)),device=device)
   eps=torch.cat([z,-z])*sigma
   pop=(center+eps).cpu().numpy();gens.append(pop)
   cases=plan(g,a)
   jobs=[(s,m,0,dual,pop[i]) for i in range(P) for s,m in cases[i]]
  else:jobs=[]
  rows,_=batch(jobs+valid)
  val=rows[len(jobs):];vals.append([r['pure'] for r in val])
  for i,r in enumerate(val):logs.append(dict(g=g,s=17+i,**r))
  if g<G:
   fitness=np.array([fit(rows[i*L:(i+1)*L],upgrade) for i in range(P)])
   for i,(job,r) in enumerate(zip(jobs,rows)):
    history.append(dict(g=g,i=i//L,s=job[0],mask=job[1],stream=stream(job[0])[1],fitness=fitness[i//L],**r))
   if upgrade:
    # PGPE with paired centered ranks, diagonal std update, ClipUp
    f=torch.tensor(fitness,device=device)
    ranks=((f[:,None]>f).double()+.5*(f[:,None]==f).double()).mean(1)-.5
    plus,minus=ranks.chunk(2); noise=eps[:P//2]
    grad=((plus-minus)[:,None]*noise).mean(0)
    velocity=.9*velocity+.24*grad/(grad.norm()+1e-12)
    velocity*=torch.clamp(.46/(velocity.norm()+1e-12),max=1)
    center=center+velocity
    ds=(((plus+minus)*.5)[:,None]*(noise.square()-sigma.square())/sigma).mean(0)
    sigma=torch.clamp(sigma+torch.clip(.55*ds,-.18*sigma,.18*sigma),.2,1.5)
   else:
    elite=np.argsort(-fitness,kind='stable')[:4]
    center+=.55*eps[torch.tensor(elite.copy(),device=device)].mean(0)
    sigma*=.975
  rec=dict(generation=g,val_pure=np.mean(vals[-1]),val_median=np.median(vals[-1]),val_ge40=np.sum(np.array(vals[-1])>=40),train_lives=g*P*L,sigma_min=min(deviations[-1]),sigma_max=max(deviations[-1]))
  print(a,g,round(rec['val_pure'],2),int(rec['val_ge40']),flush=True)
  yield rec
 write('raw/train_'+a+'.csv',history);write('raw/val_'+a+'.csv',logs)
 np.savez('raw/path_'+a+'.npz',centers=centers,sigmas=deviations,pop=gens)
def main():
 print(torch.cuda.get_device_name(),flush=True)
 loops=[evolve(a) for a in arms];evo=[[] for a in arms]
 for g in range(G+1):
  for a,it,t in zip(arms,loops,evo):
   t.append(next(it));write('results/evolution_'+a+'.csv',t)
 for it in loops:assert next(it,None) is None
 # Training-only runoff every third center over full seed roster with fixed mix
 for a in arms:
  cand=np.load('raw/path_'+a+'.npz')['centers'][::3]
  mix=[10]*10+[2,8,32,128,130,40]
  jobs=[(i+1,m,0,a!='A',z) for z in cand for i,m in enumerate(mix)]
  out,_=batch(jobs)
  score=[fit(out[i:i+16],a!='B') for i in range(0,len(out),16)]
  write('raw/runoff_'+a+'.csv',[dict(g=3*(i//16),s=j[0],mask=j[1],fitness=score[i//16],**r) for i,(j,r) in enumerate(zip(jobs,out))])
  k=int(np.argmax(score))
  assert score[k]>-10000,score
  np.savez('raw/dna_'+a+'.npz',z=cand[k].astype('f'),generation=3*k)
  print('selected',a,3*k,score,flush=True)
if __name__=='__main__': main()

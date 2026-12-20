from choose import *
G=28
POP=20
STD=.64
mode_cfg=json.loads(P('raw/mode.json').read_text())
mode=mode_cfg['mode']
def score(d):
 return .65*d['pure_v']+.25*d['late_v']+.10*d['injury_v']-85*d['fall']
def mu(r,key):
 return float(np.mean([d[key] for d in r]))
def train():
 assert mode_cfg['source']==sha('brain.cpp') and not P('raw/selection.json').exists()
 device=torch.cuda.get_device_name()
 assert 'RTX 5080' in device
 torch.cuda.manual_seed_all(985731)
 m=torch.zeros(26,device='cuda')
 sd=torch.full_like(m,STD)
 pool=[];records=[];history=[];elites=[]
 for gen in range(G):
  samples=m+sd*torch.randn(POP,26,device='cuda')
  dna=samples.cpu().numpy()
  cases=[(1,3)]*3+[(1,7) if gen%2 else (3,5),((1,3,5,7)[gen%4],)]
  jobs=[(1+(5*gen+i)%12,0,62000+gen*7+i,bad,p) for p in dna for i,bad in enumerate(cases)]
  r,_=simulate(jobs,mode,120,20,5)
  for i,d in enumerate(r):
   s,_,stream,bad,_=jobs[i]
   records.append(dict(gen=gen,candidate=i//5,seed=s,stream=stream,bad='-'.join(map(str,bad)),**d))
  R=torch.tensor([score(d) for d in r],device='cuda').view(POP,5)
  ranks=R.argsort(dim=0,stable=True).argsort(dim=0,stable=True).float()
  objective=(.7*R+.3*ranks*5)@torch.tensor([.27,.27,.27,.095,.095],device='cuda')
  idx=objective.argsort(descending=True,stable=True)[:6]
  elite=samples[idx]
  m=.40*m+.60*elite.mean(0)
  sd=(.86*sd+.14*elite.std(0)).clamp(.30,.85)
  pool.append(dna);elites.append(idx.cpu().numpy())
  history.append(m.cpu().numpy())
  print(gen,round(mu(r,'pure_v'),2),round(objective.max().item(),2),time.strftime('%T'),flush=True)
  np.savez('raw/generations.npz',pop=pool,idx=elites,centers=history)
  save(records,'results/training.csv')
 # Fixed shortlist, no validation information visible here
 candidates=[('center'+str(i),history[i]) for i in (6,13,20,27)]
 candidates.extend(('champ'+str(i),pool[i][elites[i][0]]) for i in (6,13,20,27))
 candidates.extend(('avg'+str(i),np.mean(history[i-4:i+1],axis=0)) for i in (13,20,27))
 jobs=[(s,0,81000+100*k+s,(1,3),p) for _,p in candidates for k in range(5) for s in range(1,13)]
 r,_=simulate(jobs,mode,150,30,5)
 full=[dict(candidate=candidates[i//60][0],seed=j[0],stream=j[2],**d) for i,(j,d) in enumerate(zip(jobs,r))]
 save(full,'results/retest.csv')
 values=np.array([score(d) for d in r]).reshape(-1,5,12)
 robust=values.mean((1,2))-.5*values.mean(1).std(1)/np.sqrt(12)
 winner=int(robust.argmax())
 name,genes=candidates[winner]
 np.savez('raw/stream_dna.npz',genes=genes)
 info=dict(device=device,torch=torch.__version__,numpy=np.__version__,mujoco=mj.__version__,mode=mode,
  candidate=name,scores=dict(zip([x[0] for x in candidates],robust.tolist())),
  access=sorted(files),sha={f:sha(f) for f in ['brain.cpp','brain.so','build.sh','engine.py','guard.py','choose.py','breed.py','raw/generations.npz','results/training.csv','results/retest.csv','raw/stream_dna.npz']})
 P('raw/selection.json').write_text(json.dumps(info,indent=2))
 print(info,flush=True)
if __name__=='__main__':train()

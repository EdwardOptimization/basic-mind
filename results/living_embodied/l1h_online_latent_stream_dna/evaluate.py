from breed import *
def locked():
 info=json.loads(P('raw/selection.json').read_text())
 assert all(sha(k)==h for k,h in info['sha'].items())
 return np.load('raw/stream_dna.npz')['genes']
def randomdna(s):
 return np.random.default_rng(730000+s).normal(0,STD,26).astype('f')
def valid():
 winner=locked()
 z=np.load('raw/generations.npz')
 rows=[];curve=[]
 for gen,bank in enumerate([z['pop'][0]]+[[p] for p in z['centers']]+[[winner]]):
  tasks=[(s,0,97000+k*100+s,(1,3),p) for p in bank for k in range(4) for s in range(13,17)]
  r,_=simulate(tasks,mode,150,30,5,phase='valid')
  rows.extend(dict(gen=gen,dna=i//16,seed=j[0],stream=j[2],**d) for i,(j,d) in enumerate(zip(tasks,r)))
  curve.append(dict(generation=gen,model='prior' if gen==0 else ('selected' if gen>G else 'center'),
   n=len(tasks),**{k:mu(r,k) for k in ['early','late_v','pure_v','fall','injury_v']},
   train_pure=mu([a for a in trainrows if int(a['gen'])==gen-1],'pure_v') if 1<=gen<=G else ''))
  print(curve[-1],flush=True)
 save(rows,'results/validation.csv');save(curve,'results/evolution.csv')
names=['CrutchFree-StreamDNA','Explore-Frozen','RandomDNA','Frozen-Base']
def dev():
 dna=locked()
 tasks=[(s,a,50000+s,(1,3),randomdna(s) if a==2 else dna) for s in range(101,105) for a in range(4)]
 r,l=simulate(tasks,mode,240,30,30,log=True,phase='dev')
 rows=[]
 for i,(j,d) in enumerate(zip(tasks,r)):
  rows.append(dict(seed=j[0],arm=names[j[1]],**d,p99_ms=float(np.percentile(l[i,:,8],99)/1000)))
 np.save('raw/dev.npy',l)
 np.save('raw/paired_prior.npy',np.stack([randomdna(s) for s in range(101,105)]))
 save(rows,'results/dev_summary.csv')
 P('results/access.json').write_text(json.dumps(dict(files=sorted(files),modules=sorted(k for k in sys.modules if k in ['common','synergy_stream']),pid=os.getpid(),selection=sha('raw/selection.json')),indent=2))
if __name__=='__main__':
 assert P('raw/selection.json').is_file() and not P('raw/dev.npy').exists()
 with open('results/training.csv') as fd:
  trainrows=[{k:float(v) for k,v in row.items() if k in ('gen','pure_v')} for row in csv.DictReader(fd)]
 valid()
 dev()

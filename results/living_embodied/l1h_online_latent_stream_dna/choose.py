from engine import *
import csv
def save(rows,f):
 with open(f,'w') as fd:
  w=csv.DictWriter(fd,fieldnames=rows[0])
  w.writeheader();w.writerows(rows)
if __name__=='__main__':
 gen=np.random.default_rng(8149)
 genes=gen.normal(0,.64,size=(6,26)).astype('f')
 np.save('raw/pilot_genes.npy',genes)
 rows=[]
 for mode in (0,1):
  jobs=[(s,0,50000+s+k*1234,(1,3),p) for k,p in enumerate(genes) for s in range(1,13)]
  r,_=simulate(jobs,mode,150,30,10)
  for j,d in enumerate(r):rows.append(dict(mode=mode,prior=j//12,seed=j%12+1,**d))
  print(mode,{k:round(np.mean([d[k] for d in r]),3) for k in cols},'switch',[d['switch_ms'] for d in r if not d['fall'] and d['switch_ms']>200],flush=True)
 save(rows,'results/modes.csv')
 score=[np.mean([.75*d['pure_v']+.25*d['late_v'] for d in rows if d['mode']==m]) for m in [0,1]]
 P('raw/mode.json').write_text(json.dumps(dict(scores=score,mode=int(np.argmax(score)),source=sha('brain.cpp'))))

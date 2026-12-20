from core import *
import multiprocessing as mp,csv
def score(job):
 seed,p=job
 m=life(seed,'StreamDNA',p,True)['metrics']
 return m[150:,0].mean()+.2*m[150:,1].mean()-.1*m[:150,3].mean()
if __name__=='__main__':
 rng=np.random.default_rng(501)
 p=rng.normal(0,.18,240).astype('f')
 with mp.Pool(8) as pool,open('results/breeding_curve.csv','w') as f:
  out=csv.writer(f);out.writerow(['generation','seed','parent','best','selected'])
  for i in range(8):
   candidates=[p]
   for e in rng.normal(0,.12,(4,240)).astype('f'):candidates.extend([p+e,p-e])
   seed=501+i*2
   scores=np.array(pool.map(score,[(s,x) for x in candidates for s in (seed,seed+1)])).reshape(-1,2).mean(1)
   j=scores.argmax();p=candidates[j]
   out.writerow([i,seed,scores[0],scores[j],j]);f.flush()
 # headerless float32 payload
 p.tofile('raw/stream_dna.pt')

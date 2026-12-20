from preflight import *
from seal import require_lock
def execute():
 require_lock()
 assert precheck()['passed']
 with open('raw/started.json','x') as fd:
  json.dump(dict(lock=sha('LOCK.md'),time=time.time()),fd)
 dna=locked()
 seeds=range(301,317)
 jobs=[(s,a,50000+s,bad,randomdna(s) if a==2 else dna) for bad,arms in [((1,3),(0,1,2,3)),((5,7),(0,1,3))] for s in seeds for a in arms]
 n=16500
 noise,force=map(np.stack,zip(*(weather(s,n) for s in seeds)))
 def goals(s):
  a=np.random.default_rng(s).uniform(size=(n,2))
  t=(a[:,0]*2-1)*np.pi
  return (.6+.4*a[:,1:])*np.stack((np.cos(t),np.sin(t)),1)
 g=np.stack([goals(s) for s in seeds])
 cfg=np.array([(s-301,arm,stream,sum(1<<i for i in bad)) for s,arm,stream,bad,p in jobs],np.int32)
 genes=np.array([j[-1] for j in jobs],np.float32,order='C')
 np.save('raw/formal_genes.npy',genes)
 out=np.zeros((len(jobs),len(cols)))
 logs=np.lib.format.open_memmap('raw/formal.npy',mode='w+',shape=(len(jobs),n,65),dtype='float64')
 lib.batch(c.c_void_p(model._address),len(jobs),16,15000,n,1500,mode,*map(pointer,[cfg,genes,noise,force,g,out,logs]))
 logs.flush()
 out[:,1:3]/=[1.5,1500]
 out[:,[8,9,11,12,14]]/=[12000,12,1.5,3,1.5]
 rows=[dict(seed=j[0],arm=names[j[1]],**dict(zip(cols,v.tolist())),p99_ms=np.percentile(logs[i,:,8],99)/1000) for i,(j,v) in enumerate(zip(jobs,out))]
 save(rows,'raw/formal.csv')
 P('results/formal_access.json').write_text(json.dumps(dict(pid=os.getpid(),files=sorted(files),modules=sorted(k for k in sys.modules if k in ['common','synergy_stream'])),indent=2))
if __name__=='__main__':execute()

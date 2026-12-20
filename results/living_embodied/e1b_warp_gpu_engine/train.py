from engine import *
from pgpe import sample,step
def run():
 e=Engine(2056,range(1,25),train=True)
 print('peak MiB',e.peak,gpuinfo())
 m=prior(0).astype(float);v=np.zeros_like(m)
 for g in range(1,65):
  f=Path('raw/gen%02d.npz'%g)
  if f.exists():
   a=np.load(f);m=a['after'];v=a['v'];continue
  ix,eps,genes=sample(g,m)
  info=gpuinfo()
  t=time.perf_counter()
  e.reset(genes,ix,m.astype('f'));e.replay(9250)
  o=e.collect()
  dt=time.perf_counter()-t
  x=o[:2048].reshape(256,8,18);track=o[-8:]
  after,v,food,viol=step(m,v,eps,x)
  with open('raw/staging','wb') as h:np.savez(h,before=m,after=after,v=v,genes=genes,seeds=ix+1,metrics=x,track=track,food=food,viol=viol,seconds=dt,**info)
  os.replace('raw/staging',f)
  print(g,'elapsed',round(dt,2),'seed',ix+1,'food',food.mean(),'viol',viol.mean(),'track(prev)',track[:,4].mean(),info)
  m=after
 np.savez('raw/evo_dna_warp.npz',dna=m.astype('f'))
 assert os.stat('raw/evo_dna_warp.npz').st_size<1024
 subprocess.run(['sha256sum','raw/evo_dna_warp.npz'],stdout=open('raw/freeze.sha256','w'),check=True)
 e.reset([m],np.arange(16,24))
 e.replay(9250)
 np.save('raw/track64.npy',e.collect()[:8])
if __name__=='__main__':run()

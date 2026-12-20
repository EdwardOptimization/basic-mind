import numpy as np, csv
from gpu import Engine
from alignment import reference_gene
from sim import run,fields
def main():
 d,_=reference_gene()
 seeds=[*range(17,25),*range(101,109)]
 a=Engine(16,seeds,16500)
 cpu=run(d,seeds)[0]
 gpu=a.run(d[None],seeds,np.tile([10.,1,1],(16,1)))[0]
 np.savez('raw/paired.npz',seeds=seeds,cpu=cpu,gpu=gpu)
 with open('results/sim2sim_e1b_dna.csv','w',newline='') as f:
  w=csv.writer(f)
  w.writerow(['seed']+[arm+'_'+k for arm in ['cpu','gpu'] for k in fields+['scored_pure']])
  for s,c,g in zip(seeds,cpu,gpu):w.writerow([s,*c,c[6]*(1-c[10]),*g,g[6]*(1-g[10])])
 for arm,x in [('cpu',cpu),('gpu',gpu)]:
  print(arm,x[:,[0,1,3,4,6,10,14]])
  for y in [x[:8],x[8:],x]:
   p=y[:,6]*(1-y[:,10]);print(p.mean(),np.median(p),y[:,0].mean(),y[:,3].sum(),y[:,4].max())
if __name__=='__main__': main()

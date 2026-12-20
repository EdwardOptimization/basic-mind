from gpu import Engine,wp
import numpy as np, time, csv, sys, json, subprocess
from alignment import reference_gene
def main(B):
 assert json.load(open("results/alignment_audit.json"))["max_abs_diff"]<1e-5
 d,_=reference_gene()
 seeds=list(range(1,17));cfg=np.tile([10.,1.,1.],(16,1))
 a=Engine(B,seeds)
 a.reset(d[None],seeds,cfg)
 a.replay(100,True)
 t=time.perf_counter();a.replay(1000,True)
 p=B*4000/(time.perf_counter()-t)
 a.reset(d[None],seeds,cfg)
 t=time.perf_counter();a.replay(9250)
 elapsed=time.perf_counter()-t
 out=a.collect()
 print(out[:2],flush=True)
 row=dict(B=B,physics_steps_s=p,closed_steps_s=B*37000/elapsed,lives_s=B/elapsed,seconds=elapsed,frames=9250,physics_frames=1000,peak_pool_MiB=wp.get_mempool_used_mem_high('cuda:0')/2**20,healthy_v=out[:,0].mean(),active=out[:,14].mean(),clock_error=out[:,19].max())
 assert row['active']>0 and row['healthy_v']>0
 with open('results/speed_bench.csv','a',newline='') as f:
  w=csv.DictWriter(f,fieldnames=row.keys())
  if not f.tell():w.writeheader()
  w.writerow(row)
 print(row,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))

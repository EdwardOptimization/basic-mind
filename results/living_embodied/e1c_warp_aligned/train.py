from isolate import guard
guard()
from gpu import Engine
from policy import *
from sim import decode, schedule, prefixes, margins
import csv, json, time
from pathlib import Path

def main():
 audit=json.load(open('results/alignment_audit.json'))
 assert max(audit['scalar_cpp_max_abs_diff'],audit['max_abs_diff'])<1e-5
 rows=list(csv.DictReader(open('results/speed_bench.csv')))
 assert [int(r['B']) for r in rows]==[1024,2048,4096,8192]
 assert all(min(float(r[k]) for k in ('physics_steps_s','lives_s','healthy_v','active'))>0 for r in rows)
 assert len(list(csv.DictReader(open('results/sim2sim_e1b_dna.csv'))))==16
 a=Engine(POP*4,TRAIN)
 bank=prefixes()
 np.save('raw/prefix.npy',bank)
 rng=np.random.default_rng(683503)
 state=init()
 start=time.monotonic()
 with open('results/evolution.csv','x',newline='') as f:
  write=csv.writer(f).writerow
  write('gen lives feasible min_loss best_fit center_margin elapsed'.split())
  for gen in range(1,GEN+1):
   seeds,cfg=schedule(gen)
   eps=propose(rng);dna=decode(state[0]+state[2]*eps)
   pre=margins(dna,bank)
   metrics=a.run(dna,seeds,cfg)
   order,loss,fit=ranking(metrics,pre)
   state=advance(state,eps,order)
   center,velocity,sd=state
   cm=margins(decode(center),bank)[0]
   np.savez_compressed(f'raw/generations/{gen:03}.npz',seeds=seeds,cfg=cfg,epsilon=eps,dna=dna,metrics=metrics,prefix=pre,order=order,loss=loss,fit=fit,center=center,velocity=velocity,sd=sd,center_prefix=cm)
   row=[gen,gen*POP*4,int((loss==0).sum()),loss.min(),fit[order[0]],cm[:,:2].max(),time.monotonic()-start]
   write(row);f.flush()
   if gen==1 or gen%16==0:print(*row,flush=True)
if __name__=='__main__':main()

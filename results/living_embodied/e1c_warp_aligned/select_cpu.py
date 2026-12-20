from isolate import guard
guard()
from policy import *
from sim import decode,weather,run,margins
from pathlib import Path
import time
def main():
 assert not Path('raw/evo_dna_warp_aligned.npz').exists()
 archive=[];origins=[];eligible=None
 for gen in range(1,GEN+1):
  r=dict(np.load(f'raw/generations/{gen:03}.npz'))
  j=r['order'][0]
  if r['loss'][j]==0:eligible=(gen,r['dna'][j])
  if gen%2==0 and eligible is not None:
   origins.append(eligible[0]);archive.append(eligible[1]);eligible=None
  if gen%4==0:
   origins.append(-gen);archive.append(decode(r['center']))
 candidates=np.stack(archive)
 print('tournament',len(archive),flush=True)
 start=time.monotonic()
 arena=weather(TRAIN,16500)
 def test(cfg):
  a=[]
  for i in range(0,len(candidates),12):
   a.append(run(candidates[i:i+12],TRAIN,cfg=cfg,data=arena))
   if i%48==0:print('mix' if cfg is not None else 'front',i,time.monotonic()-start,flush=True)
  return np.concatenate(a)
 front=test(None);mix=test(mixed())
 pre=margins(candidates,np.load('raw/prefix.npy'))
 order,loss,fit=tournament(front,mix,pre)
 j=order[0]
 np.savez('raw/tournament.npz',origins=origins,dna=candidates,front=front,mix=mix,prefix=pre,order=order,loss=loss,fit=fit,chosen=j)
 assert loss[j]==0
 np.savez('raw/evo_dna_warp_aligned.npz',dna=candidates[j])
 print('chosen',j,origins[j],fit[j],time.monotonic()-start,flush=True)
if __name__=='__main__':main()

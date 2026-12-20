"""Allow up to two minutes to catch a continuous 10 second window without competing compute."""
from gpu_audit import *
from threading import Event,Thread
file='results/speed_bench.csv'
if any(r['kind']=='empty_10s' for r in read(file)):sys.exit(0)
e=Engine(8192,range(1,9))
e.reset([prior(0)],np.arange(8));e.replay(100,True)
deadline=time.monotonic()+120
while time.monotonic()<deadline:
 before=gpuinfo()
 if before['other_pids']:
  time.sleep(1)
  continue
 print('start',before)
 event=Event();other=[]
 def log():
  while not event.wait(.5):
   p=gpuinfo()['other_pids']
   if p:other.append(p);return
 worker=Thread(target=log);worker.start()
 n=0;t=time.perf_counter()
 while time.perf_counter()-t<10:
  e.replay(256,True);n+=256
  if other:break
 elapsed=time.perf_counter()-t
 event.set();worker.join()
 end=gpuinfo()
 print('stop',elapsed,end)
 if elapsed>=10 and not other and not end['other_pids']:
  row=dict(B=8192,kind='empty_10s',repeat=1,ticks=n,seconds=elapsed,physics_sps=8192*4*n/elapsed,loop_sps='',life_s='',cpu_ref_sps=1580000,peak_pool_MiB=e.peak,load_before=before['gpu'],load_after=end['gpu'],other_before='',other_after='',updates='',completed='')
  write(file,[row],True)
  break

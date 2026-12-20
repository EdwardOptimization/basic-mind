from engine import *
import gc
def benchmark(B,empty=False):
 start=gpuinfo()
 e=Engine(B,range(1,9))
 e.reset([prior(0)],np.arange(8));e.replay(100,True)
 rows=[]
 def speed(n):
  t=time.perf_counter();e.replay(n,True);return time.perf_counter()-t
 if empty:
  assert not start['other_pids']
  t0=time.perf_counter();n=0
  while time.perf_counter()-t0<10:
   e.replay(128,True);n+=128
  elapsed=time.perf_counter()-t0
  end=gpuinfo()
  assert not end['other_pids']
  return [dict(B=B,kind='empty_10s',repeat=1,ticks=n,seconds=elapsed,physics_sps=B*4*n/elapsed,loop_sps='',life_s='',cpu_ref_sps=1580000,peak_pool_MiB=e.peak,load_before=start['gpu'],load_after=end['gpu'],other_before='',other_after='',updates='',completed='')]
 for rep in range(3):
  before=gpuinfo()
  dt=speed(768)
  after=gpuinfo()
  rows.append(dict(B=B,kind='physics',repeat=rep+1,ticks=768,seconds=dt,physics_sps=B*4*768/dt,loop_sps='',life_s='',cpu_ref_sps=1580000,peak_pool_MiB=e.peak,load_before=before['gpu'],load_after=after['gpu'],other_before=before['other_pids'],other_after=after['other_pids'],updates='',completed=''))
 genes=[prior(i) for i in range(128)]
 e.reset(genes,np.arange(8));e.replay(64)
 before=gpuinfo();e.reset(genes,np.arange(8));wp.synchronize()
 t=time.perf_counter()
 e.replay(9250)
 dt=time.perf_counter()-t
 x=e.collect()
 end=gpuinfo()
 assert x[:,13].mean()>0
 rows.append(dict(B=B,kind='loop',repeat=1,ticks=9250,seconds=dt,physics_sps='',loop_sps=B*4*9250/dt,life_s=B/dt,cpu_ref_sps=1580000,peak_pool_MiB=e.peak,load_before=before['gpu'],load_after=end['gpu'],other_before=before['other_pids'],other_after=end['other_pids'],updates=x[:,13].mean(),completed=len(x)))
 return rows
def sim():
 genes=[np.load('raw/gen%02d.npz'%max(g,1))['after' if g else 'before'].astype('f') for g in range(0,65,16)]
 assert np.array_equal(genes[-1],np.load('raw/evo_dna_warp.npz')['dna'])
 e=Engine(48,list(range(17,25))+list(range(101,109)),T=16500)
 # Standard duration matched diagnostics: all checkpoints on tracking only, final on dev.
 idx=np.r_[np.tile(np.arange(8),5),np.arange(8,16)]
 dna=np.stack(genes+[genes[-1]])
 e.reset(dna,np.arange(8))
 cfg=np.zeros((48,4),'i');cfg[:,0]=idx;cfg[:,1]=10;cfg[:,2]=15000
 e.buffers[1].assign(cfg)
 e.replay(16500);x=e.collect()
 np.savez('raw/warp330.npz',track=x[:40].reshape(5,8,18),dev=x[-8:])
 print('Warp standard',x[-8:,4])
def first():
 from cpu import life
 a=Engine(16,range(1,17),train=True)
 a.reset([prior(0)],np.arange(16));a.replay(1)
 z=np.column_stack([a.buffers[13].numpy(),a.d.qpos.numpy()])
 x=np.stack([life(s,prior(0),dead=inj(s),T=9250,perturb=True)[1] for s in range(1,17)])
 np.savez('raw/first.npz',warp=z,cpu=x)
 print('first action qpos',np.max(abs(z[:,38:46]-x[:,38:46])),np.max(abs(z[:,46:]-x[:,46:])))
if __name__=='__main__':
 dest='results/speed_bench.csv'
 if 'empty' not in sys.argv:
  if not Path('raw/warp330.npz').exists():sim()
  gc.collect()
  if not Path('raw/first.npz').exists():first()
  for B in [1024,2048,4096,8192]:
   if not Path(dest).exists() or not any(int(r['B'])==B for r in read(dest)):
    gc.collect()
    rows=benchmark(B);print(rows[-1]);write(dest,rows,True)
 if not gpuinfo()['other_pids'] and not any(r['kind']=='empty_10s' for r in read(dest)):
  gc.collect()
  rows=benchmark(8192,True);print(rows);write(dest,rows,True)
 print('benchmark finish',gpuinfo())

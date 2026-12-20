from assess import *
def evolution():
 out=[];sim=np.load('raw/warp330.npz')['track']
 dt=0
 for g in range(65):
  track=np.load('raw/gen%02d.npz'%(g+1))['track'] if g<64 else np.load('raw/track64.npy')
  a=np.load('raw/gen%02d.npz'%g) if g else None
  sec=float(a['seconds']) if g else 0.
  dt+=sec
  ck=(g%16==0)
  out.append(dict(generation=g,training_lives=g*2048,seconds=sec,elapsed=dt,seeds=' '.join(map(str,a['seeds'])) if g else '',train_mean_distance_survival=float(a['food'].mean()) if g else '',train_feasible=float(np.mean(a['viol']==0)) if g else '',train_fall=float(a['metrics'][:,:,10].mean()) if g else '',clipup_norm=np.linalg.norm(a['v']) if g else '',track185_healthy=track[:,0].mean(),track185_early=track[:,2].mean(),track185_late=track[:,3].mean(),track185_pure=track[:,4].mean(),track185_storm_lives=int(np.count_nonzero(track[:,7])),warp330_pure=sim[g//16,:,4].mean() if ck else '',cpu330_pure=numeric(read('raw/cpu_track%02d.csv'%g),None,'pure_v').mean() if ck else '',other_pids=str(a['other_pids']) if g else '',gpu=str(a['gpu']) if g else ''))
 return out
def paired(rows):
 w=np.load('raw/warp330.npz')
 result=[]
 def add(group,g,source,cpurows):
  for o,b in zip(source,cpurows,strict=True):
   r=dict(split=group,generation=g,seed=int(b['seed']),seconds=330)
   for k in ('healthy_v','storm_on','storm_v','early_v','late_v','pure_v','fall','return_ms','updates'):
    x=float(o[names.index(k)]);y=float(b[k])
    r['warp_'+k]=x;r['cpu_'+k]=y;r['drift_'+k]=x-y
   result.append(r)
 for j,g in enumerate(range(0,65,16)):add('track',g,w['track'][j],read('raw/cpu_track%02d.csv'%g))
 add('dev',64,w['dev'],[i for i in rows if i['arm']==arms[0]])
 return result
def stats(sim):
 result=[]
 for group in ['track','dev']:
  for k in ['healthy_v','storm_on','pure_v','late_v']:
   s=[r for r in sim if r['split']==group]
   x,y=[np.array([float(r[pre+k]) for r in s]) for pre in ['warp_','cpu_']]
   result.append(dict(split=group,metric=k,n=len(x),gpu_mean=x.mean(),cpu_mean=y.mean(),delta=(x-y).mean(),mae=abs(x-y).mean(),rmse=np.sqrt(np.mean((x-y)**2)),pearson=np.corrcoef(x,y)[0,1] if x.std()*y.std()>0 else None,disagreement=int(np.sum((x>0)!=(y>0))) if k=='storm_on' else None))
 return result
def speeds():
 rows=read('results/speed_bench.csv');out=[]
 for B in [1024,2048,4096,8192]:
  subset=[r for r in rows if int(r['B'])==B]
  phys=[float(i['physics_sps']) for i in subset if i['kind']=='physics']
  x,=[i for i in subset if i['kind']=='loop']
  v=float(x['loop_sps'])
  out.append(dict(B=B,phys=np.median(phys)/1e6,low=min(phys)/1e6,high=max(phys)/1e6,loop=v/1e6,life=float(x['life_s']),ratio=v/1580000,retain=v/np.median(phys),other=','.join(sorted({i[k] for i in subset for k in ('other_before','other_after') if i[k]})) or '无'))
 return out
def audit():
 dev=read('results/dev_summary.csv')
 evo=evolution()
 sim=paired(dev)
 a=gates(dev)
 a['formal_lives']=128 if a['pass1'] and a['pass2'] else 0
 f=np.load('raw/first.npz')
 errors=np.max(abs(f['cpu']-f['warp']),axis=0)
 a.update(training_lives=131072,training_ticks=131072*9250,training_substeps=131072*37000,generations=64,crn_per_generation=8,track_seeds=[17,24],train_seconds=evo[-1]['elapsed'],dev_lives=len(dev),cpu_dev_damage_torque_checks=len(dev)*12000*4*2,first_action_max=float(errors[38:46].max()),first_qpos_max=float(errors[46:].max()),sim2sim=stats(sim),speed=speeds(),dev_max_control_ms=max(numeric(dev,None,'p99_ms')),dev_max_total_ms=max(numeric(dev,None,'total_p99_ms')),evo_max_total_ms=max(numeric(dev,arms[0],'total_p99_ms')),solver_limit_log_lines=Path('raw/train.log').read_text().count('solver iterations limit reached'),peak_pool_MiB=max(float(r['peak_pool_MiB']) for r in read('results/speed_bench.csv')),dna_sha256=hashlib.sha256(Path('raw/evo_dna_warp.npz').read_bytes()).hexdigest(),last_gpu_check=json.loads(Path('raw/last_gpu.json').read_text()))
 a['all_arms_total_p99_under_0_2']=bool(a['dev_max_total_ms']<.2)
 a['empty_physics_sps']=[float(r['physics_sps']) for r in read('results/speed_bench.csv') if r['kind']=='empty_10s']
 return evo,sim,a
if __name__=='__main__':
 Path('raw/last_gpu.json').write_text(json.dumps(gpuinfo()))
 evo,sim,a=audit();write('results/evolution.csv',evo);write('results/sim2sim.csv',sim)
 Path('results/audit.json').write_text(json.dumps(a,indent=2,allow_nan=False,ensure_ascii=False))

from cpu import *
arms=['EvoDNA','Explore-Frozen','RandomDNA','L1e-HandRef','Birth']
def final():
 return np.load('raw/evo_dna_warp.npz')['dna']
def numeric(rows,arm,k):
 return np.array([float(r[k]) for r in rows if arm is None or r['arm']==arm])
def evaluate(seeds,side,output,formal=False):
 if formal:
  subprocess.run(['sha256sum','--quiet','-c','raw/formal_release.sha256'],check=True)
 else:assert list(seeds)==list(range(101,109))
 dna=final()
 if side=='front':
  subprocess.run([sys.executable,'-I','-B','handref.py','formal' if formal else 'dev'],check=True)
 rows=[]
 for s in seeds:
  for arm in arms[:5 if side=='front' else 3]:
   dest=Path('raw/%s_%d_%s.csv'%(side,s,arm))
   if arm=='L1e-HandRef':
    row=read('raw/hand%d.csv'%s)[0]
   elif dest.exists():row=read(dest)[0]
   else:
    gene=prior(10000+s) if arm=='RandomDNA' else dna
    mode={'Explore-Frozen':1,'Birth':2}.get(arm,0)
    row,_,_=life(s,gene,mode,10 if side=='front' else 160,save=dest.with_suffix('.npz'))
    write(dest,[row])
   rows.append(dict(arm=arm,**row))
  print(side,s,'complete')
 write(output,rows)
 return read(output)
def gates(rows):
 a=lambda k,arm=arms[0]:numeric(rows,arm,k)
 vs=a('pure_v')
 baseline=np.mean([float(r['pure_v']) for i in range(1,17) for r in read('raw/prior%02d.csv'%i)])
 cpu_track=numeric(read('raw/cpu_track64.csv'),None,'pure_v').mean()
 parity_error=parity(final())
 g1={'symmetry':(parity_error,'<',1e-6),'healthy_mean':(a('healthy_v').mean(),'>=',450),'health_updates':(a('health_updates').sum(),'==',0),'storm_lives':(np.count_nonzero(a('storm_on')),'==',0),'return_ms':(np.max(a('return_ms')[a('fall')==0],initial=0),'<=',200),'p99_ms':(a('p99_ms').max(),'<',.2),'max_torque':(numeric(rows,None,'torque').max(),'==',0)}
 g2={'gain':(cpu_track-baseline,'>=',25),'pure_median':(np.median(vs),'>=',60),'pure_mean':(vs.mean(),'>=',75),'late_mean':(a('late_v').mean(),'>=',80),'pure40':(np.sum(vs>=40),'>=',6),'vs_frozen':((vs-a('pure_v',arms[1])).mean(),'>=',40),'vs_random':((vs-a('pure_v',arms[2])).mean(),'>=',30),'vs_hand':((vs-a('pure_v',arms[3])).mean(),'>=',15),'climb':((a('late_v')-a('early_v')).mean(),'>=',20)}
 def check(g):
  return {k:dict(value=float(x),op=op,threshold=v,passed=bool({'<':x<v,'<=':x<=v,'>=':x>=v,'==':x==v}[op])) for k,(x,op,v) in g.items()}
 g1,g2=check(g1),check(g2)
 return dict(gate1=g1,gate2=g2,pass1=all(r['passed'] for r in g1.values()),pass2=all(r['passed'] for r in g2.values()),prior_mean=float(baseline),validation_mean=float(cpu_track),symmetry_trials=100000,zero_backprop=True,bytes=final().nbytes,archive_bytes=Path('raw/evo_dna_warp.npz').stat().st_size)
def holm(p):
 order=np.argsort(p)
 x=np.empty(len(p))
 x[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
 return x
def contrasts(f,r):
 from scipy.stats import rankdata,ttest_rel
 def compare(rows,ctrl,k,other=None):
  a=numeric(rows,arms[0],k);b=numeric(rows,arms[ctrl],other or k)
  d=a-b;z=d[d!=0]
  ranks=rankdata(abs(z))
  scores=np.array([0.])
  for j in ranks:scores=np.r_[scores+j,scores-j]
  pw=np.mean(abs(scores)>=abs(np.sign(z)@ranks))
  return dict(side='front' if rows is f else 'rear',metric=k,against=arms[ctrl]+' '+(other or k),diff=d.mean(),t_p=ttest_rel(a,b).pvalue,w_p=pw)
 out=[compare(f,1,'late_v'),compare(f,1,'pure_v'),compare(f,0,'late_v','early_v'),compare(f,2,'late_v'),compare(f,2,'pure_v'),compare(f,3,'pure_v'),compare(r,1,'late_v'),compare(r,1,'pure_v')]
 for k in ('t','w'):
  for row,p in zip(out,holm([i[k+'_p'] for i in out])):row[k+'_holm']=p
 for row in out:row['passed']=bool(row['diff']>0 and max(row['t_holm'],row['w_holm'])<.05)
 return out
def main():
 for f in ['protocol','implementation','freeze','evaluation']:
  subprocess.run(['sha256sum','--quiet','-c','raw/'+f+'.sha256'],check=True)
 while not Path('raw/cpu_track64.csv').exists():time.sleep(2)
 rows=evaluate(range(101,109),'front','results/dev_summary.csv')
 stats=gates(rows)
 print(stats)
 passed=stats['pass1'] and stats['pass2']
 stats['formal_lives']=0
 if passed:
  files=['LOCK.md','raw/evo_dna_warp.npz','results/dev_summary.csv']+sorted(str(p) for glob in ['*.py','*.cu','*.h','*.cpp','*.so'] for p in Path('.').glob(glob))
  subprocess.run(['sha256sum']+files,stdout=open('raw/formal_release.sha256','x'),check=True)
  f=evaluate(range(601,617),'front','results/summary.csv',True)
  r=evaluate(range(601,617),'rear','results/unseen_rear_summary.csv',True)
  write('results/contrasts.csv',contrasts(f,r))
  stats['formal_lives']=len(f)+len(r)
 Path('raw/gates.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()

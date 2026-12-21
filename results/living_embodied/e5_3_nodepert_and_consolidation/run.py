from common import *
import os
groups=['WP','NP','WP+Cons','NP+Cons']
controls=['E3','Explore-Frozen','Frozen-Base']
tags=[f'{g}_r{r}' for g in groups for r in (1,2)]
extra=np.array([.00125,4.,.65,1.1,1.3],'f')
header+=',first_ms,fall_ms,sat_sum,sigma_sum,slow,peak'
@lru_cache(None)
def lib(n):
 a=ct.CDLL('./stage.so')
 assert getattr(a,'init'+str(n))()==0
 return a
def encode(tag):
 if tag in controls:return [0,2,3][controls.index(tag)],e3
 return 4+groups.index(tag[:-3]),np.load('raw/'+tag+'.npz')['dna']
def evaluate(tag,k,first,num,mode,g):
 assert (first,num) in [(3201,24),(3201,1),(3001,8)]
 if first==3201:check('frozen')
 n=6 if k==3 else 8
 assert g.shape==(57 if mode>=6 else 52,) and g.dtype=='f'
 f=getattr(lib(n),'batch'+str(n));f.argtypes=[ct.c_char_p]+[ct.c_int]*4+[ct.c_void_p]*4
 args=(g.astype('d'),*weather(first,num,n))
 file=Path(f'tmp/batch{os.getpid()}.csv')
 assert f(bytes(file),first,num,k,mode,*ptr(*args))==28
 rows=[];tm=[]
 for line in file.read_text().splitlines():
  t=line.startswith('@')
  v=(line[2:] if t else line).split(',')
  v[2]=tag
  (tm if t else rows).append(','.join(v))
 file.unlink()
 return rows,tm
def suite(name,config,first,num):
 rows=[];tim=[]
 for tag,mode,g in config:
  for k in range(4):
   a,b=evaluate(tag,k,first,num,mode,g)
   rows+=a;tim+=b
  print(time.ctime(),name,tag,flush=True)
 for key,h,rr in [(name,header,rows),(name+'_timing',times,tim)]:
  with open('results/'+key+'.csv','x') as f:f.write(h+'\n'+'\n'.join(rr)+'\n')
def calibrate(name):
 suite(name,[(g,i,e3 if i<6 else np.r_[e3,extra]) for i,g in enumerate(groups,4)],3001,8)
 rr=list(csv.DictReader(open('results/'+name+'.csv')))
 for g in groups:
  for test in tests:
   a=[x for x in rr if x['arm']==g and x['test']==test and x['branch']=='live']
   up={s for s in range(3001,3009) if min(float(x['low']) for x in a if int(x['seed'])==s)>0}
   print(g,test,'up',len(up),'prefix opens',sum(int(x['active']) for x in a if int(x['start'])<60),'max delay up',max([int(x['last_ms']) for x in a if int(x['seed']) in up and x['start']=='300' and test!='crawler'] or [0]),'awake',sum(int(x['active'])>0 for x in a if x['start']=='60'),flush=True)
if __name__=='__main__':
 check('inputs')
 if sys.argv[1]=='validate':
  check();check('frozen')
  suite('validation',[(t,*encode(t)) for t in tags+controls],3201,24)
 else:calibrate(sys.argv[1])

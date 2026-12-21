from common import *
import os
groups=['Bout-Full','Bout-NoRatchet']
controls=['E3','Explore-Frozen','Frozen-Base','WP_r2']
tags=[f'{g}_r{r}' for g in groups for r in (1,2)]
matched=['FullOff_r1','FullOff_r2']
wp='../e5_3_nodepert_and_consolidation/raw/WP_r2.npz'
header+=',first_ms,fall_ms,sat_sum,sigma_sum,slow,peak,pairs,captures,returns,stops'
@lru_cache(None)
def lib(n):
 a=ct.CDLL('./stage.so')
 assert getattr(a,'init'+str(n))()==0
 return a
def encode(tag):
 if tag in matched:return 6,np.load('raw/Bout-Full'+tag[-3:]+'.npz')['dna']
 if tag=='WP_r2':return 4,np.load(wp)['dna']
 if tag in controls:return [0,2,3][controls.index(tag)],e3
 return 5+groups.index(tag[:-3]),np.load('raw/'+tag+'.npz')['dna']
def evaluate(tag,k,first,num,mode,g):
 assert (first,num) in [(3201,24),(3201,1),(3001,8)]
 if first==3201:check('frozen')
 n=6 if k==3 else 8
 assert g.shape==(34 if mode>=5 else 52,) and g.dtype=='f'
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
if __name__=='__main__':
 check('inputs');check();check('frozen')
 suite('validation',[(t,*encode(t)) for t in tags+controls+matched],3201,24)

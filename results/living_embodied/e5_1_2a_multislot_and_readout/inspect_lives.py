from run import *
import json
from collections import defaultdict
@lru_cache(None)
def observer(n,j):
 m=ct.CDLL(f'./inspect{n}_{j}.so')
 assert m.init()==0
 m.inspect.argtypes=[ct.c_int]*3+[ct.c_void_p]*6+[ct.c_int]
 return m
def replay(path,first,count,arms,write=False):
 raw=defaultdict(list)
 for row in csv.DictReader(open('results/'+path+'.csv')):
  if row['branch']=='live':raw[row['arm'],row['test']].append(row)
 counts={};size={}
 for name,mode,dna in arms:
  genes=np.load(dna)['dna'].astype('d')
  for test in tests if mode!=2 else ['aba']:
   ls=raw[name,test]
   n=6 if test=='crawler' else 8
   T=25500 if test=='aba' else 16500
   m=observer(n,len(genes)-34)
   size[str((n,len(genes)-34))]=[m.footprint(0),m.footprint(1)]
   out=np.zeros((count*T//1500,10))
   watch=14 if name=='Memory' and test=='gain' else -1
   events=np.zeros((1500,6))
   args=(genes,*data(first,count,n,T,len(genes)-34),out,events)
   assert m.inspect(count,tests.index(test),mode,*(x.ctypes.data for x in args),watch)==28
   expected=np.array([[r[k] for k in 'sum_v low active caps last_ms torque checks used diff'.split()] for r in ls],float)
   assert np.array_equal(out[:,:9],expected),(name,test)
   counts[name+'_'+test]=dict(n=count,ticks=count*T,changes=int(out[:,9].sum()))
   if watch>=0:
    lines=['start_ms,end_ms,duration_ms,opening_run,opening_level,peak_level,low_up,slot']
    start=None
    for i,e in enumerate(events):
     if e[3]>0 and start is None:start=i
     if start is not None and (e[3]==0 or i==1499):
      end=i+int(e[3]>0)
      lines.append(','.join(map(str,[start*20,end*20,(end-start)*20,int(events[start,1]),events[start,0],events[start:end,0].max(),events[start:end,5].min(),int(events[start,4])])))
      start=None
    dest=Path('results/late_3115.csv')
    text='\n'.join(lines)+'\n'
    if write:dest.write_text(text)
    else:assert dest.read_text()==text
 return dict(lives=counts,bytes_bank_brain=size)
def inspect_all(second=True,write=False):
 check()
 res=[replay('part1',3101,32,[('Memory',1,anchor),('Single',2,anchor),('E3',0,anchor)],write)]
 if second:
  check('frozen')
  res.append(replay('part2',3201,24,[(f'J{j}r{r}',1,f'raw/J{j}r{r}.npz') for j in [18,20] for r in [1,2]]))
 return res
if __name__=='__main__':print(inspect_all(False,True))

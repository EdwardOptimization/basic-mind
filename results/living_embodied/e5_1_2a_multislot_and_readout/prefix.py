from run import *
def events():
 check();check('frozen')
 rows=list(csv.DictReader(open('results/part2.csv')))
 lines=['arm,seed,first_nonpositive_up_end_ms,first_active_start_ms,awake_healthy,sum_v,low']
 for j in (18,20):
  m=ct.CDLL(f'./prefix6_{j}.so');assert m.init()==0
  m.prefix.argtypes=[ct.c_void_p]*5
  for r in (1,2):
   tag=f'J{j}r{r}'
   g=np.load(f'raw/{tag}.npz')['dna'].astype('d')
   p=np.zeros(5)
   args=(g,*data(3217,1,6,16500,j),p)
   m.prefix(*(x.ctypes.data for x in args))
   z,=[q for q in rows if q['arm']==tag and q['test']=='crawler' and q['seed']=='3217' and q['start']=='0']
   assert np.array_equal(p[1:],np.array([z[k] for k in ('onset','active','sum_v','low')],float))
   lines.append(','.join([tag,'3217',*map(str,p)]))
 return '\n'.join(lines)+'\n'
if __name__=='__main__':Path('results/prefix_3217.csv').write_text(events())

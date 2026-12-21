from run import *
def trace():
 m=ct.CDLL('./audit.so')
 raw={(r['test'],r['seed'],r['H'],r['start']):r for r in csv.DictReader(open('results/dev.csv')) if r['branch']=='live'}
 header='test,seed,H,start,sum_v,caps,low,active,last_ms,torque,checks,first_idle_ms,expression_returns,first_closed_ms,first_reopen_ms,reopens,last_permitted_ms,fit_count,residual_ss,predicted_ss,max_abs_w'
 lines=[header]
 for n in (8,6):
  paths=[folder+x for x in (['quad.xml','net.bin'] if n==8 else ['crawler.xml','crawler.bin'])]
  assert getattr(m,'init'+str(n))(*(p.encode() for p in paths))==0
  fn=getattr(m,'trace'+str(n))
  fn.argtypes=[ct.c_char_p,ct.c_int,ct.c_int]+[ct.c_void_p]*5
  g=np.load(ref)['dna'].astype('d')
  args=(g,*weather(3001,8,n,16500),extra(3001,8,n)[0])
  for h in [5,8,12]:
   for test in ([0,1,2] if n==8 else [3]):
    with tempfile.TemporaryDirectory(dir='tmp') as d:
     tmp=Path(d)/'trace'
     assert fn(bytes(tmp),test,h,*(a.ctypes.data for a in args))==28
     rows=tmp.read_text().splitlines()
     for row in rows:
      vals=row.split(',');r=raw.pop(tuple(vals[:4]))
      assert all(r[k]==v for k,v in zip(header.split(',')[:11],vals))
     lines.extend(rows)
 assert not raw
 return '\n'.join(lines)+'\n'
if __name__=='__main__':Path('results/replay_trace.csv').write_text(trace())

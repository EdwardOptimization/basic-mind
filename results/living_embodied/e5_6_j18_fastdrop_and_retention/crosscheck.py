import arena as e
import ctypes as ct
from pathlib import Path
def compare():
 e.check('references')
 ref=ct.CDLL('../e5_5_stage1_grand_showdown/exam.so')
 raw=Path('results/dev.csv').read_text().splitlines()[1:]
 out=[];cnt=0
 for name in e.dev:
  for test in e.tests[:-1]:
   a,b=e.evaluate(3001,8,test,name)
   out.extend(a)
   if name!=e.orig:continue
   n=6 if test=='crawler' else 8
   paths=[e.folder+x for x in (['quad.xml','net.bin'] if n==8 else ['crawler.xml','crawler.bin'])]
   if test in ('aba','crawler'): assert getattr(ref,'init'+str(n))(*(p.encode() for p in paths))==0
   f=getattr(ref,'batch'+str(n)); f.argtypes=e.lib(n).batch.argtypes
   data=(e.np.load(e.ref)['dna'].astype('d'),*e.weather(3001,8,n,25500 if test=='aba' else 16500))
   with e.tempfile.TemporaryDirectory(dir='.') as dr:
    p=Path(dr)/'ref'
    assert f(bytes(p),3001,8,e.tests.index(test),1,0,0,*(x.ctypes.data for x in data))==28
    base=[x for x in p.read_text().splitlines() if not x.startswith('@')]
    assert base==[x.rsplit(',',3)[0].replace(e.orig,'1') for x in a]
    cnt+=len(base)
 assert out==raw
 return {'all_dev_non_timing_rows':len(out),'orig_vs_e55_native_rows':cnt}
if __name__=='__main__':
 print(e.json.dumps(compare()))

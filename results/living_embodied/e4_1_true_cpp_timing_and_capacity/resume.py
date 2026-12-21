"""Resume with packed archives, keeping evolve.py's exact sampling and update functions."""
import evolve,study
from storage import *
source=Path('evolve.py').read_text()
head=source.index('  if path.exists():')
tail=source.index('  if g in slots:')
source=source[:head]+'''  if path.with_suffix('.bin').exists():
   sec,peak,dt,hh,bad,fall,scores=load(path)
   assert dt==delay and hasharr(d)==hh[0] and hasharr(np.asarray(sc))==hh[4]
   fit=scores.mean(1);order=np.lexsort((np.arange(128),-fit,fall,bad));j=order[0]
   state=advance(state,e,order)
   assert hh[1]==hasharr(*state) and hh[2]==hasharr(d[j])
  else:
   out=run(a,d,sc,delay);sec=time.monotonic()-t
   order,bad,fall,fit,scores=rank(out,sc);j=order[0]
   state=advance(state,e,order)
   keep(path,state,d,j,delay,bad,fall,sc,scores,sec,out[:,:,15].max(),hasharr(out))
'''+source[tail:]
env={'__name__':'resumed','load':load,'hasharr':hasharr,'keep':keep}
exec(compile(source,'evolve.py','exec'),env)
study.train_arm=env['train_arm']
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','--quiet','selection.sha256'],check=True)
 study.phase2()

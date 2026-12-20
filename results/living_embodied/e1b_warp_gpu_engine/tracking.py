from cpu import *
def track():
 for g in [0,16,32,48,64]:
  file=Path('raw/gen%02d.npz'%max(1,g))
  while not file.exists():time.sleep(4)
  center=np.load(file)['after' if g else 'before'].astype('f')
  dest='raw/cpu_track%02d.csv'%g
  if not Path(dest).exists():
   rows=[life(s,center)[0] for s in range(17,25)]
   write(dest,rows)
   print('CPU check',g,np.mean([x['pure_v'] for x in rows]))
  if not g:
   for j in range(1,17):
    dest='raw/prior%02d.csv'%j
    if Path(dest).exists():continue
    rows=[dict(draw=j,**life(s,prior(1000+j))[0]) for s in range(17,25)]
    write(dest,rows)
    print('baseline',j,np.mean([x['pure_v'] for x in rows]))
if __name__=='__main__':track()

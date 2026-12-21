from protocol import *
def locked():
 subprocess.run(['sha256sum','-c','--quiet','lock.sha256'],check=True)
def breed(a,rep,delay):
 state=init(a);pool=[];curves=[]
 tag=f'{a}_{rep}'
 for g in range(1,33):
  t=time.monotonic();path=Path(f'raw/{tag}_g{g:02}.npz')
  sc=train(rep,g)
  e,d=propose(rep,g,state)
  if path.exists():
   with np.load(path) as f:
    out=f['out'];sec=float(f['seconds'])
    assert np.array_equal(f['dna'],d) and np.array_equal(f['sc'],sc) and f['delay']==delay
  else:
   out=run(a,d,sc,delay);sec=time.monotonic()-t
  order,bad,fall,fit,scores=rank(out,sc);j=order[0]
  state=advance(state,e,order)
  if not path.exists():
   archive(path,sc=sc,dna=d,delay=delay,out=out,order=order,center=state[0],velocity=state[1],sd=state[2],seconds=sec)
  if g in slots:pool.extend([center(state[0]),d[j]])
  row=dict(arm=a,rep=rep,gen=g,lives=g*512,seconds=sec,elite=j,feasible=((bad+fall)==0).sum(),
   bad=bad[j],falls=fall[j],fit=fit[j],median_fit=np.median(fit),front=scores[j,0],mixed=scores[j,1],crawler=scores[j,2])
  curves.append(row)
  write(f'results/curve_{tag}.csv',curves)
  if g%8==0:print(time.strftime('%T'),tag,g,round(fit[j],3),row['feasible'],round(sec,2),flush=True)
 locked()
 d=np.stack(pool);sc=finals();f=Path(f'raw/{tag}_final.npz')
 if not f.exists():
  t=time.monotonic();out=run(a,d,sc,delay);archive(f,dna=d,sc=sc,out=out,seconds=time.monotonic()-t)
 with np.load(f) as data:
  assert np.array_equal(d,data['dna']);out=data['out']
 order,bad,fall,fit,scores=rank(out,sc);j=order[0]
 frozen=Path(f'raw/{tag}.npz')
 if not frozen.exists():archive(frozen,dna=d[j],delay=delay,rep=rep,arm=a,id=j)
 assert np.array_equal(np.load(frozen)['dna'],d[j])
 rows=[];long=[]
 for pos,i in enumerate(order):
  rows.append(dict(arm=a,rep=rep,id=i,gen=slots[i//2],source=['center','elite'][i%2],rank=pos+1,
   bad=bad[i],falls=fall[i],fit=fit[i],front=scores[i,0],mixed=scores[i,1],crawler=scores[i,2]))
  for (seed,k,m),r in zip(sc,out[i]):
   long.append(dict(arm=a,rep=rep,id=i,group=groups[k],seed=seed,mask=m,**dict(zip(fields,r))))
 write(f'results/final_{tag}.csv',rows);write(f'results/conditions_{tag}.csv',long)
 print('frozen',tag,j,bad[j],fall[j],fit[j],flush=True)
 return (int(bad[j]),int(fall[j]),-float(fit[j]),rep)
def train_arm(a,delay):
 locked()
 reps=[breed(a,i,delay) for i in range(3)]
 win=min(reps)[3]
 record=dict(arm=a,delay=delay,keys=reps,representative=win,sha256=[digest(f'raw/{a}_{i}.npz') for i in range(3)])
 path=Path(f'results/{a}_seal.json')
 if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(record))
 else:dump(path,record)
 return win
if __name__=='__main__':
 locked()
 assert lib.invariants()==0
 for a in ['A','Atau']:train_arm(a,a=='Atau')

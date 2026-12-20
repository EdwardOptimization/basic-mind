from audit import *
def crosscheck():
 proof={}
 for a in ARMS:
  meta=check_train(a)
  u=pd.read_csv('raw/runoff_'+a+'.csv')
  v=pd.read_csv('raw/val_'+a+'.csv')
  dna=np.load('raw/dna_'+a+'.npz')['z']
  m=meta['generation']
  val=v[v.g==m].assign(mask=10)
  expect=pd.concat([u[u.g==m],val])
  actual,_=batch([(int(r.s),int(r.mask),0,a!='A',dna) for r in expect.itertuples()])
  delta=(expect[keys].to_numpy()-pd.DataFrame(actual)[keys].to_numpy())
  assert np.max(abs(delta))<1e-7,(a,np.max(abs(delta)))
  proof[a]=dict(checked=len(actual),max_diff=float(np.max(abs(delta))))
 print(proof);Path('raw/rechecked.json').write_text(json.dumps(proof))
if __name__=='__main__':crosscheck()

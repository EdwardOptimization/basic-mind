from evolve import *
def archive():
 origin=[];candidates=[]
 for g in range(1,GEN+1):
  with np.load(record(g)) as r:
   # One elite and one center per pair of generations.
   if g%2:
    prev=(r['loss'].min(),r['best'])
   else:
    k,d=(g-1,prev[1]) if prev[0]<r['loss'].min() else (g,r['best'])
    candidates.extend([d,q.decode(r['center'])]);origin.extend([k,-g])
 return np.array(origin),np.stack(candidates)
def test(sim,d,seed,cfg=None):
 w=sim.weather(seed,16500)
 rows=[]
 for i in range(0,len(d),12):
  rows.append(sim.run(d[i:i+12],seed,data=w,cfg=cfg))
  print(sim.N,'mix' if cfg is not None else 'front',i+len(rows[-1]),time.monotonic(),flush=True)
 return np.concatenate(rows)
def main():
 assert not Path("raw/evo_dna_500k.npz").exists()
 ids,d=archive()
 assert len(d)==164 and len(np.unique(d,axis=0))==164
 mix,cfg=final_cfg()
 front=test(q,d,TRAIN);other=test(q,d,TRAIN,mix);crawler=test(c,d,TRAIN,cfg)
 qp=q.margins(d,q.prefixes());cp=c.margins(d,c.prefixes())
 order,loss,fit=rank(front,other,crawler,qp,cp)
 j=order[0]
 np.savez_compressed('raw/tournament.npz',origins=ids,dna=d,front=front,mix=other,crawler=crawler,qm=qp,cm=cp,order=order,loss=loss,fit=fit,chosen=j)
 print('champion',j,ids[j],loss[j],fit[j],'feasible',int((loss==0).sum()),flush=True)
 assert loss[j]==0
 with open('raw/evo_dna_500k.npz','xb') as f:np.savez(f,dna=d[j])
 Path('raw/evo_dna_500k.npz').chmod(0o444)
 Path('raw/selection.sha256').write_text(''.join(f'{digest(f)}  {f}\n' for f in ['raw/evo_dna_500k.npz','raw/tournament.npz']))
 prior=np.random.default_rng(771633).normal(0,.36,(48,52))
 genes=np.vstack([q.decode(prior),*[q.decode(np.load(record(g))['center']) for g in CHECKPOINTS],d[j]])
 a=test(q,genes,VALID);b=test(c,genes,VALID,cfg[:8])
 np.savez_compressed('raw/validation.npz',seeds=VALID,ids=CHECKPOINTS,dna=genes,metrics=a,crawler=b)
 print('validation done',flush=True)
if __name__=='__main__':main()

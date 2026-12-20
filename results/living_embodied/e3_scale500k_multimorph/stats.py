from examine import *
def diagnostic():
 r=dict(np.load('raw/tournament.npz'))
 a=physical(r['front'])[:,:,0]
 b=physical(r['crawler'])[:,:,0]
 f,m,c=[score(r[k]) for k in ['front','mix','crawler']]
 ix=np.nonzero(r['loss']==0)[0]
 j=int(r['chosen'])
 # Post-freeze sensitivity of the ranking, never use for re-selection.
 k=ix[(.65*f+.15*m)[ix].argmax()]
 return dict(selected_front=a[j].mean(),selected_crawler=b[j].mean(),rank_front=1+int((f[ix]>f[j]).sum()),rank_crawler=1+int((c[ix]>c[j]).sum()),quad_only_id=int(k),quad_only_front=a[k].mean(),quad_only_crawler=b[k].mean(),feasible=len(ix),front_crawler_correlation=float(np.corrcoef(f[ix],c[ix])[0,1]) if len(ix)>1 else None)

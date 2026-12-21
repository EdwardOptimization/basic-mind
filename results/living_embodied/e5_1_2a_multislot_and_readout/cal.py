from run import *
m=ct.CDLL('./base.so');assert m.init()==0
m.measure.argtypes=[ct.c_int]+[ct.c_void_p]*4
g=np.load('../e3_scale500k_multimorph/raw/evo_dna_500k.npz')['dna'].astype(float)
w,a,_=weather(3001,8,8,16500)
out=np.empty((8,16500,38),'f')
def unit(x):
 return x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))
with open('results/base.csv','w') as fp:
 print('test,period,min,q01,q10,q50,q90,q99,max,max10floor',file=fp)
 for k in [1,2,3]:
  m.measure(k,*(x.ctypes.data for x in (g,w,a,out)))
  mx=out.max(-1)
  for tag,l,r in [('healthy',0,1500),('storm',1500,3000),('fault',3000,15000),('post',15010,16500)]:
   v=mx[:,l:r]
   print(k,tag,*np.quantile(v,[0,.01,.1,.5,.9,.99,1]),np.lib.stride_tricks.sliding_window_view(v,10,axis=1).min(-1).max(),sep=',',file=fp)
  sig=unit(np.maximum(out[:,3050:15000]-2,0).mean(1))
  if k==1:front=sig
  print(k,np.round(sig.mean(0),2),np.round((front*sig).sum(1),2))
  print('repair',mx[:,15000:15012].max(0))

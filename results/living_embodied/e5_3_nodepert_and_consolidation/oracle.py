from common import *
lib=ct.CDLL('./oracle.so')
domains=[('front',8,10),('rear',8,160),('crawler40',6,40),('crawler32',6,32)]
@lru_cache(None)
def setup(n):
 assert getattr(lib,'init'+str(n))()==0
 pre=getattr(lib,'prefix'+str(n));pre.argtypes=[ct.c_void_p]*4
 args=(e3.astype('d'),*weather(3001,8,n))
 pre(*ptr(*args))
 f=getattr(lib,'search'+str(n));f.argtypes=[ct.c_int]*3+[ct.c_void_p]*2
 pre.restype=f.restype=None
 return args,f
def evaluate(n,mask,w,mode):
 args,f=setup(n)
 out=np.empty((len(w),8,6))
 assert w.dtype=='f' and w.shape[1:]==(n,18)
 wx=args[1][:,3000:4500]
 if mode=='still':save=wx.copy();wx.fill(0)
 f(len(w),mask,mode!='gated',*ptr(w,out))
 if mode=='still':wx[:]=save
 assert np.isfinite(out).all()
 return out
def score(x):
 v,c,l,h=x.T[:4];up=(l>0)&(h>0)
 return (((v>=40)&(c>=1)&up).sum(0)*10000+((np.clip(v,-20,300)+2*c)*up).sum(0))
def search(name,n,mask,gens=None):
 setup(n)
 t=time.monotonic();r=np.random.default_rng(3001+mask+n)
 best=np.zeros((n,18),'f');high=-np.inf;trace=[]
 while len(trace)<gens if gens else time.monotonic()-t<59:
  pop=14
  z=r.normal(size=(pop,n,18))
  size=r.choice([.022,.06,.15,.32],(pop,1,1))
  w=np.clip(best+z*size,-1.5,1.5).astype('f')
  if not trace:w[0]=best
  x=evaluate(n,mask,w,'pure')
  s=score(x);a=s.argmax()
  if s[a]>high:best=w[a].copy();high=s[a];win=x[a]
  trace.append([len(trace)+1,high,win[:,0].mean(),win[:,0].min()])
 print(name,len(trace),time.monotonic()-t,trace[-1],flush=True)
 return best,win,trace
if __name__=='__main__':
 check('oracle')
 with open('results/oracle.csv','x') as fp,open('results/search.csv','x') as log:
  wr=csv.writer(fp).writerow;wr('task mode seed speed caps prefix_low low torque active'.split())
  cw=csv.writer(log).writerow;cw('task generation score mean min'.split())
  for name,n,m in domains:
   best,win,trace=search(name,n,m)
   np.save('raw/oracle_'+name,best)
   for row in trace:cw([name,*row])
   for mode in ('pure','still','gated'):
    x=evaluate(n,m,best[None],mode)[0]
    if mode=='pure':assert np.array_equal(x,win)
    for i,y in enumerate(x):wr([name,mode,3001+i,*y])
   fp.flush();log.flush()

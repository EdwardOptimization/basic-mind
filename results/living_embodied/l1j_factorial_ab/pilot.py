from guard import *
install()
import numpy as np,runpy
Quad=runpy.run_path(str(EXT/'quad_env.py'))['Quad']
f=np.fromfile('raw/model.bin','f')
def net(x,off,i,h,o):
 a,b,c,d,e,g=np.split(f[off:off+i*h+h+h*h+h+h*o+o],np.cumsum([i*h,h,h*h,h,h*o]))
 return e.reshape(o,h)@np.tanh(c.reshape(h,h)@np.tanh(a.reshape(h,i)@x+b)+d)+g
def run(s):
 q=Quad(s);x=q.reset();p=[];r=np.random.default_rng(s+20000);noise=r.normal(size=(4500,38));wind=r.normal(size=(4500,3))
 for t in range(4500):
  k=10 if 1500<=t<3000 else 1
  x=x+(.0005*k*noise[t]).astype('f')
  u=np.tanh(net(x,0,38,128,8));y=net(np.r_[x,u],22536,46,64,38)*f[-76:-38]
  p.append(np.r_[x,y])
  x,v,_=q.step(u,(1,3) if 3000<=t<4200 else (),wind[t]*.2*k,False)
 np.save('.tmp/pilot%d'%s,p)
if __name__=='__main__':
 import concurrent.futures
 with concurrent.futures.ProcessPoolExecutor(8) as pool:list(pool.map(run, range(1,9)))

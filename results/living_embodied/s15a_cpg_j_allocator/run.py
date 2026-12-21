import numpy as np, ctypes as ct, subprocess
from pathlib import Path
def check():
 for name in ('initial','inputs'):subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
def weather():
 wx=np.zeros((16,16500,41)); goals=np.empty((16,2048,2))
 for i in range(16):
    s=8001+i%8
    D=(8 if i<8 else 6)*3+14
    gen=np.random.default_rng(20000+s)
    wx[i,:,:D]=gen.normal(size=(16500,D))*.0005
    wx[i,:,D:D+3]=gen.normal(size=(16500,3))*.2
    wx[i,1500:3000]*=10
    a,l=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
    goals[i]=np.column_stack((l*np.cos(a),l*np.sin(a)))
 return wx,goals
arms=['S15-Full','S15-FrozenJ','S15-ShuffledJ','S15-NoMacro']
tests=['front','rear','gain','mask40','mask32']
times=np.array([4,6,10,15,20,25,29,40,50,59,60,61,63,65,70,80,90,120,150,180,210,240,269,270,285,299,300,301,303,305,310,320,329],dtype='i')*50
tasks=np.array([[s,j,a] for a in range(4) for j in range(5) for s in range(8001,8009)],'i')
def run(so='./stage.so',with_diag=True):
 check()
 lib=ct.CDLL(so);lib.init()
 wx,goals=weather()
 raw=np.zeros((len(tasks),330,15));diag=np.zeros((len(tasks),len(times),98));stats=np.zeros((len(tasks),4))
 lib.evaluate(len(tasks),*(ct.c_void_p(x.ctypes.data) for x in [tasks,wx,goals,raw,diag,times]),len(times) if with_diag else 0,ct.c_void_p(stats.ctypes.data))
 assert np.isfinite(raw).all() and np.isfinite(stats).all() and np.isfinite(diag).all()
 return raw,diag[:40],stats
if __name__=='__main__':
 assert __debug__
 raw,diag,stats=run()
 with open('results/dev.npz','xb') as f:np.savez_compressed(f,tasks=tasks,times=times,raw=raw,diag=diag,stats=stats)
 print(((raw[:,:,2].min(1)>0)&(raw[:,270:300,0].mean(1)*20>=40)).reshape(4,5,8).sum(2))
 print(raw[:40,10:30,0].mean(1).reshape(5,8).mean(1)*20,stats.max(0))

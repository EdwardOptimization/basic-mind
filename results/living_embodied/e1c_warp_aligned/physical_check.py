import ctypes as ct, numpy as np
def check():
 seeds=range(101,109)
 arms=['EvoDNA-WarpAligned','Explore-Frozen','RandomDNA','Frozen-Base']
 tr=[np.load('raw/'+a+'.npz')['trace'] for a in arms]
 tr.append(np.stack([np.load(f'raw/hand_{s}.npy') for s in seeds]))
 log=np.ascontiguousarray(np.vstack(tr+[tr[0]]),'d')
 goals=[];wind=[];shadow=[]
 for s in seeds:
  g=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2))
  theta=g[:,0]
  goals.append(g[:,1:]*np.column_stack([np.cos(theta),np.sin(theta)]))
  r=np.random.default_rng(20000+s)
  r.standard_normal((16500,38))
  w=r.standard_normal((16500,3))*.2;w[1500:3000]*=10;wind.append(w)
  sh=np.zeros((16500,2),'f');sh[3000:15000]=np.random.default_rng(90000+s).uniform(-1,1,(12000,2))
  shadow.append(sh)
 arrays=[log,np.stack(goals),np.stack(wind),np.stack(shadow),np.zeros((48,4))]
 rc=ct.CDLL('./independent.so').play(48,*[ct.c_void_p(a.ctypes.data) for a in arrays])
 e=arrays[-1]
 assert not rc and e.max()<1e-8 and not e[:,3].any(),(rc,e)
 return dict(zip(('v_abs','up_abs','pos_abs','torque'),map(float,e.max(0))))
if __name__=='__main__':print(check())

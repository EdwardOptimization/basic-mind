import numpy as np,ctypes as ct, csv,sys,types
from pathlib import Path
B=Path('../e3_scale500k_multimorph')
dna=np.fromfile('raw/panel.bin','<f4').reshape(32,52)
def sim(n):
    code=(B/'sim8.py').read_text().split('def schedule')[0].replace('N=8',f'N={n}').replace('set(range(1,25))','set(range(1,9)) | set(range(1101,1125))')
    code=code.replace('def weather(seeds, T):','def full(seeds, T):')
    code+='\ndef weather(seeds,T):\n w,g,n=full(seeds,16500)\n return w[:,:T].copy(),g,n[:,:T].copy()\n'
    mod=types.ModuleType('sim'+str(n));sys.modules[mod.__name__]=mod
    exec(code,mod.__dict__)
    return mod
def gpu(n):
    code=(B/'gpu.py').read_text().replace('./kernels',str(B)+'/kernels')
    mod=types.ModuleType('gpu'+str(n));mod.__file__=mod.__name__+'.py'
    exec(code,mod.__dict__)
    return mod
def cfg(n):
    a=np.ones((8,3))
    a[:,0]=[10]*8 if n==8 else [10,2,40,32,10,8,40,32]
    return a
if __name__=='__main__':
    engine=sys.argv[1]
    seeds=list(range(1,9))
    for n in (8,6):
        m=sim(n)
        if engine=='Warp':g=gpu(n)
        for mode,T in [('Long',16500),('Short',9250)]:
            print(engine,n,mode,flush=True)
            if engine=='Warp':
                e=g.Engine(256,seeds,T)
                print('start',flush=True)
                r=e.run(dna,seeds,cfg(n))
                print('done',flush=True)
                del e
            else:r=m.run(dna,seeds,training=T==9250,cfg=cfg(n))
            with open(f'results/{engine}{mode}{n}.csv','w') as fp:
                out=csv.writer(fp)
                out.writerow(['id','seed','mask']+m.fields)
                for i in range(32):
                    for j,s in enumerate(seeds):out.writerow([i,s,int(cfg(n)[j,0]),*r[i,j]])
            print('saved',flush=True)

from pathlib import Path
import numpy as np,hashlib,shutil,csv
A=Path('../e1c_warp_aligned')
B=Path('../e3_scale500k_multimorph')
anchors=[A/'raw/evo_dna_warp_aligned.npz',B/'raw/evo_dna_500k.npz']
def digest(b):return hashlib.sha256(b).hexdigest()
def make():
    code=(B/'sim8.py').read_text().split('def decode(z):')[1].split('def weather')[0]
    ns={'np':np}
    exec('def decode(z):'+code.replace('y = a + b * z','return a,b,positive\n    y = a + b * z'),ns)
    a,b,pos=ns['decode'](np.zeros(52))
    rng=np.random.default_rng(420032)
    for i,path in enumerate(anchors):
        x=np.load(path)['dna']
        z=(x.astype(float)-a)/b
        z[pos]=np.log(x[pos].astype(float)/a[pos])/b[pos]
        for j,sd in enumerate([0]+[.10]*5+[.25]*5+[.45]*5):
            if j==0:y=x
            else:
                q=np.clip(z+sd*rng.standard_normal(52),-4,4)
                y=a+b*q
                y[pos]=a[pos]*np.exp((b*q)[pos])
            yield ('E1c','E3')[i],j,sd,y.astype('<f4')
if __name__=='__main__':
    files=[p/'raw'/f for p in (A,B) for f in ('quad.xml','net.bin')]+[B/'raw/crawler.xml',B/'raw/crawler.bin']+anchors
    assert all(digest(f.read_bytes()).startswith(h) for f,h in zip(anchors,('af63a664','31a01827')))
    for p in files:shutil.copyfile(p,'raw/'+p.name)
    files+=[p/f for p in (A,B) for f in ['core.hpp','native.cpp','build.sh']]+[B/f for f in ['env.sh','sim8.py','gpu.py','policy.py','controller.cu','kernels8.so','kernels6.so']]+[A/'native.so',B/'native8.so']
    Path('inputs.sha256').write_text(''.join(f'{digest(p.read_bytes())}  {p}\n' for p in files))
    with open('results/candidates.csv','w') as fp,open('raw/panel.bin','wb') as payload:
        w=csv.writer(fp);w.writerow(['id','anchor','rep','sigma','sha256'])
        for idx,(name,j,sd,x) in enumerate(make()):
            assert x.nbytes==208
            w.writerow([idx,name,j,sd,digest(x.tobytes())]);payload.write(x.tobytes())

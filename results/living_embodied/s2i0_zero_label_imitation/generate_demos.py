import runtime
import ctypes as ct, numpy as np, subprocess
subprocess.run(['bash','build.sh','generate_demos','demo'],check=True)
record=ct.CDLL(str(runtime.ROOT/'tmp/demo.so')).record
def get(seed,*args):
 x=np.empty((500,3),'f')
 audit=np.zeros(2)
 record(seed,ct.c_void_p(x.ctypes.data),ct.c_void_p(audit.ctypes.data),*map(ct.c_double,args))
 return x,audit

import csv,io
def atlas(x):
    z=x.reshape(-1,50,3).mean(1,dtype='d')/[.2,.2,.8]
    z/=np.maximum(1,np.linalg.norm(z,axis=1)/3)[:,None]
    c=np.zeros((24,3));m=1
    for a in z:
        if m<24 and ((c[:m]-a)**2).sum(1).min()>.1225:
            c[m]=a;m+=1
    q=c[:m]-c[:m].mean(0)
    return .5*np.log2(np.linalg.det(np.eye(3)+q.T@q/(m*.1225)))
def generate(verify=False):
    rows=[]
    for mode,first,n,names in [('train',7001,12,['S-Weave','Figure-8','Stop-Hold-Reverse','Orbit-Spin']),('test',7901,8,['Test-Weave','Test-Fig8','Test-Switch','Test-Orbit'])]:
        clips=[]
        for i in range(n):
            seed=first+i
            x,(low,warn)=get(seed)
            assert low>0 and warn==0 and np.isfinite(x).all()
            f=i//(n//4)
            hold=np.linalg.norm(x[200:300,:2],axis=1).mean() if f==2 else None
            assert hold is None or hold<=.06
            clips.append(x)
            rows.append(dict(library=mode,seed=seed,family=names[f],upright=1,min_R8=low,warnings=int(warn),mean_vx=x[:,0].mean(dtype='d'),max_vx=x[:,0].max(),max_abs_vx=abs(x[:,0]).max(),max_abs_wz=abs(x[:,2]).max(),hold_speed=hold,V_demo=atlas(x)))
        z=np.stack(clips);V=atlas(z)
        for row in rows[-n:]:row['V_library']=V
        print(mode,abs(z).max((0,1)),V)
        assert V>=1.5 and abs(z[:,:,0]).max()>=.15 and abs(z[:,:,2]).max()>=.45
        path=f'raw/demos_{mode}.npz'
        if not verify:np.savez_compressed(path,s_other=z)
        with np.load(path,allow_pickle=False) as d:
            assert d.files==['s_other'] and d['s_other'].shape==(n,500,3) and d['s_other'].dtype==np.float32 and d['s_other'].tobytes()==z.tobytes()
    b=io.StringIO()
    wr=csv.DictWriter(b,rows[0].keys());wr.writeheader();wr.writerows(rows)
    path=runtime.ROOT/'results/demo_library.csv'
    if not verify:path.write_bytes(b.getvalue().encode())
    assert b.getvalue().encode()==path.read_bytes()
if __name__=='__main__':generate()

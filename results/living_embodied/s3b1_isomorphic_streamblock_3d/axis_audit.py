"""Extract three components of the already locked replay score on identical trajectories."""
from analysis import *
import host
def audit_axes():
    checklocks('exam.sha256')
    # Instrument a copy. Reuse three output slots only after the meter finishes.
    src=Path('native.cpp').read_text().replace('Meter meter{};', 'Meter meter{}; double proj[3]{};').replace('    meter.add', '''    if(a[30]==2){
      R z[21];sense(d->qpos,d->qvel,k,z);
      if(z[3]>0)for(int axis=0;axis<3;axis++)proj[axis]+=a[22+axis]*z[axis];
    }
    meter.add''').replace('  mj_deleteData(d);','''  for(int axis=0;axis<3;axis++)out[24*i+14+axis]=proj[axis]/200.;
  mj_deleteData(d);''')
    Path('cache/axes.cpp').write_text(src)
    import mujoco
    m=Path(mujoco.__file__).parent
    subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fopenmp','-fPIC','-shared','-I.','-I'+str(m/'include'),'cache/axes.cpp',str(m/'libmujoco.so.4.2.0'),'-Wl,-rpath,'+str(m),'-lcrypto','-Wno-deprecated-declarations','-o','cache/axes.so'],check=True)
    prev=host.lib
    host.lib=ct.CDLL('./cache/axes.so')
    rows=[]
    try:
        for b in all_bodies:
            a,h=trial(b,champions(),[[i,s,64,i//3,1] for i in range(9) for s in range(32)],range(3000000,3000032))
            z=np.load(f'raw/{b}_N64.npz')
            assert h.tobytes()==z['trajectory'].tobytes()
            ix=np.r_[0:14,17:24]
            assert np.array_equal(a[:,ix],z['metrics'].reshape(-1,24)[:,ix])
            assert abs(a[:,14:17].mean(1)-a[:,20]).max()<1e-12
            for name,group in zip(names,a.reshape(9,32,24)):
                rows.append([b,name,*group[:,14:17].mean(0),group[:,20].mean()])
    finally:host.lib=prev
    return table(['body','champion','X','Y','Yaw','K_walk_child'],rows)
if __name__=='__main__':Path('results/walk_axes.csv').write_text(audit_axes())

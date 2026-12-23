from select_b1 import *
import itertools
def hand_trials(d,arms):
 m=subprocess.check_output(['python','-c','import mujoco,pathlib;print(pathlib.Path(mujoco.__file__).parent)'],text=True).strip()
 subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fopenmp','-Wno-deprecated-declarations','-fPIC','-shared','-I'+m+'/include','hand.cpp',m+'/libmujoco.so.4.2.0','-Wl,-rpath,'+m,'-lcrypto','-o','cache/hand.so'],check=True)
 lib=ct.CDLL('./cache/hand.so')
 targets=np.vstack([np.eye(3),-np.eye(3),np.array(list(itertools.product((-1.,1.),repeat=3)))/np.sqrt(3.)])
 order=[];noise=[]
 for s in range(800001,800017):
    rng=np.random.default_rng(s)
    order.append(np.concatenate([rng.permutation(14) for _ in range(3)]))
    noise.append(np.random.default_rng(s+100000).standard_normal((9300,24)))
 order=np.array(order,'i');noise=np.array(noise,'f');arms=arms.astype('i')
 for n in (16,24):
    x=np.zeros((6,16,8));h=np.zeros((6,16,32),'u1')
    lib.probe(f'raw/hand{n}.xml'.encode(),n,*map(ptr,[d,arms,order,targets,noise,x,h]))
    assert np.isfinite(x).all()
    print(n,x.mean(1),flush=True)
    yield f'raw/hand{n}.npz',x,h
if __name__=='__main__':
 locked('models.sha256')
 for path,x,h in hand_trials(*clearance()):
    assert not Path(path).exists()
    np.savez_compressed(path,x=x,h=h)

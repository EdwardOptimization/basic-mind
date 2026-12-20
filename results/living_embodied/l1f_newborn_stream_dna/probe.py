from rig import *
import multiprocessing as mp, csv
def test(arg):
    seed,amp,tau=arg
    q=Quad(seed);assert seed in TRAIN
    q.reset()
    invert(q)
    r=np.random.default_rng(seed+890)
    x=np.zeros(8); a=np.exp(-1/tau); b=np.sqrt(1-a*a)
    hi=-1.; joint=0.; zmax=0.; hits=0; speed=0.
    for k in range(1500):
        x=a*x+b*r.normal(size=8)
        o,_,_=q.step(np.tanh(amp*x),audit=False)
        hi=max(hi,float(o[24]));joint=max(joint,np.max(abs(o[:8])))
        zmax=max(zmax,q.d.qpos[2]);speed=max(speed,np.linalg.norm(q.d.qvel[3:5]))
        hits+=int(np.any(q.d.contact.geom[:,1]>1))
    return (seed,amp,tau,hi,joint,zmax,hits,speed)
if __name__=='__main__':
    with mp.Pool(10) as pool:
        data=pool.map(test,[(s,a,t) for a in (.5,1.5,8) for t in (.2,2,5,15,40) for s in TRAIN[:8]])
    with open('results/physical_probe.csv','w') as f:
        w=csv.writer(f);w.writerow('seed gain tau_steps max_up max_abs_q max_z leg_contact_frames peak_omega_xy'.split());w.writerows(data)
    print(np.max(data,axis=0))

import runtime, ctypes as ct, json, subprocess
from streams import sequence,np
from train import PGPE
from pathlib import Path
def ptr(x):return ct.c_void_p(x.ctypes.data)
def run():
    subprocess.run(['bash','build.sh','probe','probe'],check=True)
    lib=ct.CDLL('./tmp/probe.so')
    dna=PGPE().mean[3,1].astype('f')
    dna[70]=-3
    results={}
    N=32
    plans=np.zeros((4*N,46,4))
    for i in range(4*N):
        q=sequence(3400+i//4,'probe' if i%4==2 else 'train')
        plans[i,:len(q)]=q
    for body in ['quad','crawler']:
        out=np.zeros((4*N,512))
        lib.probe(f'raw/{body}.xml'.encode(),len(out),ptr(plans),ptr(dna),ptr(out))
        np.savez_compressed('raw/probe_'+body+'.npz',plans=plans,data=out,dna=dna)
        d=out[::4]
        slopes=plans[::4,:16,2:].reshape(-1,2)
        y,lab=np.unique(slopes,axis=0,return_inverse=True)
        imu=d[:,16:144].reshape(-1,8)
        tilt=d[:,400:432].reshape(-1,2)
        split=len(lab)//2
        def means(a):return np.array([a[:split][lab[:split]==j].mean(0) for j in range(4)])
        pred=((imu[split:,None]-means(imu))**2).sum(2).argmin(1)
        row=dict(stone_K=d[:,1:3].mean(0).tolist(),jitter_K=out[1::4,1:3].mean(0).tolist(),
            stone_falls=d[:,0].sum(),jitter_falls=out[1::4,0].sum(),imu_accuracy=(pred==lab[split:]).mean(),tilt=means(tilt).tolist(),slopes=y.tolist(),
            active_min=out[2::4,3].min(),active_at_30s=out[2::4,6].mean(),checks=out[:,4].sum(),torque=out[:,5].max())
        row['passed']=bool(row['stone_falls']==0 and row['imu_accuracy']>=.9 and max(map(abs,row['stone_K']+row['jitter_K']))<.02 and row['active_min']>28 and row['checks']==N*350*4*2 and row['torque']==0)
        print(body,row,flush=True)
        results[body]=row
    Path('results/probe.json').write_text(json.dumps(results,indent=2))
    assert all(x['passed'] for x in results.values())
if __name__=='__main__':run()

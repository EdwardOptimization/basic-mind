import runtime, ctypes as ct, json, subprocess
from streams import sequence,np,SLOPE
from train import PGPE
from pathlib import Path
def ptr(x):return ct.c_void_p(x.ctypes.data)
def run(slope=SLOPE):
    subprocess.run(['bash','build.sh','probe','probe'],check=True)
    lib=ct.CDLL('./tmp/probe.so')
    dna=PGPE().mean[3,1].astype('f')
    dna[70]=-2.5
    results={}
    N=32
    plans=np.zeros((5*N,48,5))
    for i in range(5*N):
        q=sequence(3400+i//5,i%5==2,slope)
        if i%5==4:q[:]=[.22,0,0,0,0]
        plans[i,:len(q)]=q
    for body in ['quad','crawler']:
        out=np.zeros((5*N,128))
        lib.probe(f'raw/{body}.xml'.encode(),len(out),ptr(plans),ptr(dna),ptr(out))
        np.savez_compressed('raw/probe_'+body+'.npz',plans=plans,data=out,dna=dna)
        row=dict(slope=slope,active_min=out[2::5,3].min(),active_max=out[2::5,3].max(),steady30=out[4::5,3].max(),steady_x=out[4,7],steady_falls=out[4,0],checks=out[:,4].sum(),torque=out[:,5].max())
        ok=True
        for k,name in enumerate(['stone','jitter']):
            d=out[k::5]
            row[name+'_K']=d[:,1:3].mean(0).tolist()
            row[name+'_U']=(1-d[:,8:11].sum(0)/d[:,11:14].sum(0)).tolist()
            ok &= not d[:,0].any() and max(map(abs,row[name+'_K']))<.02
        row['budget_remaining']=24-row['steady30'];row['cooldown_saturated']=bool(row['steady30']==15)
        row['passed']=bool(ok and row['steady30']<=4 and row['steady_falls']==0 and row['active_min']>28 and row['checks']==N*350*4*2 and row['torque']==0)
        print(body,row,flush=True)
        results[body]=row
    Path('results/probe.json').write_text(json.dumps(results,indent=2))
    assert all(x['passed'] for x in results.values())
if __name__=='__main__':run()

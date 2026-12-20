from run_l1b import *
import multiprocessing as mp
def trial(args):
    arm,s,lr=args
    cfg=dict(lr=lr,threshold=1.6,interval=8,capacity=1024)
    d=run(arm,s,cfg)
    a=d['trace']
    rows=[dict(speed=b[:,0].mean(),caps=int(b[:,1].sum()),upright=b[:,2].mean(),recruit=int(b[:,7].sum()),updates=int(b[:,8].sum()),win=b[:,5].mean()) for b in np.split(a,[1500,3000,9000,12000])]
    z=np.flatnonzero(a[12000:,5]==0)
    r=dict(arm=arm,seed=s,cfg=cfg,segments=rows,peak=a[:,3].max(),snap=int(z[0]*20) if z.size else None,p99=np.percentile(a[:,4],99),probe_equal=np.array_equal(d['3000'],d['12000']))
    print(arm,s,lr,rows[3],r['snap'],flush=True)
    return r
if __name__=='__main__':
    with mp.Pool(6) as pool:
        rows=pool.map(trial,[(a,s,l) for a in ARMS[:3] for l in ([.00003,.0001] if a==ARMS[0] else [.000001,.000005]) for s in [1,2]])
    json.dump(rows,open('results/calibration.json','w'),indent=2)

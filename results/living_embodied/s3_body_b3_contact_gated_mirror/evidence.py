"""Summarize all gate conditions, including those after the first failed assertion."""
from gate import *
def collect():
    assert audit()
    par=json.loads(Path('results/parity.json').read_text())
    parity(par)
    out=dict(parity=par,static=True,bodies={},failed=[])
    batches=[]
    for name,n in train.items():
        ref=unpack(f'raw/{name}_native.npz')
        gpu=unpack(f'raw/{name}_batch384.npz')
        z=unpack(f'raw/{name}_zero.npz')
        pop=unpack(f'raw/{name}_prefix.npz')['x']
        a,b=ref['m8'],ref['m6']
        zero=np.concatenate([f[k].reshape(-1,32) for f in [z,ref] for k in ['m2','m7']])
        x=gpu['x'].astype(float).reshape(2,3,384,2,32)
        batches.append(x)
        peaks=safe(x,n,4608)
        safe(zero,n,2);safe(a,n,1)
        for arr in (pop,b):
            assert np.isfinite(arr).all() and not arr[...,[28,29,30]].any()
            assert arr[...,19].max()<160 and arr[...,22].max()<24
        assert np.array_equal(a[...,20],b[...,20]) and np.array_equal(a[...,16],b[...,16])
        assert np.all(zero[:,2]==1) and np.max(abs(zero[:,[0,5]]))<.01
        obs=ref['obs8'].reshape(32,600,6)
        r=np.array([np.corrcoef(t[:,:3].ravel(),t[:,3:].ravel())[0,1] for t in obs])
        err=abs(r-a[...,16].ravel()).max()
        assert err<1e-7
        val=np.median(a[...,16])
        if val<=.05:out['failed'].append(name+' fwd_r')
        out['bodies'][name]=dict(fwd_r=val,inv_r=np.median(a[...,17]),fwd_check_error=err,
            full_native=np.median(pop[...,16]),full_gpu=np.median(x[1,...,16]),
            full_native_quartiles=np.percentile(pop[...,16],[25,75]).tolist(),
            both_worlds=int((pop[...,16]>.05).all(1).sum()),U_min=zero[:,2].min(),
            K_max=abs(zero[:,0]).max(),K_mean_max=abs(zero[:,5]).max(),
            torque_checks=int(sum(q[...,29].sum() for q in (x,zero,a))),F_max=0,
            gpu_peaks=peaks.tolist(),seconds=float(gpu['sec']))
    s=domains(np.stack(batches)).mean(2)
    out.update(positive_S=(s>0).sum(-1).tolist(),joint=(s>0).all(0).sum(-1).tolist(),
        minutes=sum(a['seconds'] for a in out['bodies'].values())*100*1.1/60)
    assert (s>0).any(-1).all() and out['minutes']<=65
    return out
if __name__=='__main__':
    data=collect()
    Path('results/gate_failed.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))

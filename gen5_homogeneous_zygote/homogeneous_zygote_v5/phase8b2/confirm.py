"""Replication of two post-panel observations, restricted to development seeds."""
from supplement import *
def calculate(lib):
    blind=np.zeros((2,8192,12),'i4')
    first=np.zeros((2,8192,3),'i4')
    pairs=np.zeros((6,2048,12),'i4')
    g=chromosomes()[0]
    lib.confirm(ptr(g),ptr(blind),ptr(first),ptr(pairs))
    d={}
    for i,k in enumerate(['sweep576','flux768']):
        a=blind[i];r=a[:,0];keep=r>0
        d[k]=dict(n=len(r),R=r.mean(),positive=int(keep.sum()),survive=int((a[:,10]>0).sum()),
                  maximum=int(r.max()),positive_hard=np.bincount(a[keep,3]).tolist(),
                  first_shell_t=first[i,keep,0].tolist(),first_shell_xy=first[i,keep,1:].tolist(),
                  positive_seeds=(820000+np.flatnonzero(keep)).tolist())
    rng=np.random.default_rng(8822)
    for i,n in enumerate(['base','greyscale','permute_colors_each_tick','reset_color','plastic_off','zero_delta']):
        dif=pairs[i,:,0]-pairs[0,:,0]
        thresholds=np.quantile(np.concatenate([dif[rng.integers(len(dif),size=(500,len(dif)))].mean(1)
                                    for _ in range(40)]),[.025,.975])
        d[n]=dict(**dict(zip(STATS,pairs[i].mean(0).tolist())),diff=dif.mean(),interval=thresholds.tolist())
    return d,dict(blind=blind,first=first,pairs=pairs)
def run_audit(save=False):
    with tempfile.TemporaryDirectory() as tmp: d,raw=calculate(compiled(tmp))
    if save:
        dump(OUT/'counterexamples.json',d,True)
        with (OUT/'counterexamples.npz').open('xb') as f:np.savez_compressed(f,**raw)
    assert d==json.loads((OUT/'counterexamples.json').read_text())
    with np.load(OUT/'counterexamples.npz') as f:
        for k,v in raw.items():assert v.tobytes()==f[k].tobytes()
    print('control replication passed')
if __name__=='__main__':run_audit('--write' in sys.argv)

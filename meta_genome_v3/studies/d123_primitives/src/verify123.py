"""Host-only, one archive argument."""
from forge import *
def compare(d):
    r=read(d/'rtx/result.json');a=read(d/'a100/out/result.json')
    assert r['size']==a['size']==[964,28,284,476,8,192,192]
    assert r['trial']==a['trial'] and r['proof']==a['proof'] and len(r['proof'])==11
    eq(np.load(d/'rtx/sample.npz').files,np.load(d/'a100/out/sample.npz').files)
    for k,v in np.load(d/'rtx/sample.npz').items():eq(v,np.load(d/'a100/out/sample.npz')[k])
    for path in ('rtx/unit.log','a100/out/unit.log','logs/sanitize.log'):
        assert (d/path).read_text().strip().endswith('PASS 16')
    assert sha(d/'rtx/unit.log')==sha(d/'a100/out/unit.log')==sha(d/'logs/sanitize.log')
    q=np.array([x['totals'] for x in r['trial']])
    print('counts',dict(zip(LABELS,q[0].tolist())))
    print('events',q[:,2].sum(),'moves',q[:,3].sum(),'deaths',np.sum([x['fatal'] for x in r['trial']],axis=0))
    h=[np.mean([k['million'] for k in b['speed']]) for b in [r,a]]
    print('million',h,'rtx primary',int(np.rint(96*h[0]/sum(h))))
if __name__=='__main__':compare(Path(sys.argv[1]))


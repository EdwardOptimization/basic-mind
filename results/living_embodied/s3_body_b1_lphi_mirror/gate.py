from sanity import *
from engine import Batch
import re
def audit():
 code=Path('body.hpp').read_text()
 assert not re.search(r'\b(?:sin|cos|sinf|cosf|hopf|rbf|softmax|nlms|prims|reward|external|morph|channel_id)\b',code,re.I)
 assert all('inv[' not in l or 'fwd[' not in l for l in code.splitlines() if 'R fwd[' not in l)
 assert 'eff[c]' in code and 'cell(obs[m]*io,lag[c],uhat[c],w)' in code
 assert 'cell(lag[c]*iu,y[j],pred[j],w)' in code
 assert 'cut' not in code and 'z[31]' not in code
def gate():
 audit()
 summary={}
 d=samples()
 timing=0
 for body,n in zip(train,[8,6]):
    a,y=fixture_data(body,n)
    np.savez('raw/'+body+'_fixture.npz',a=a,y=y)
    r=check(np.tile(d[:3],(2,1)),[0]*3+[1]*3,a,y)
    assert r['external']==r['permutation']==0 and r['units']<.01 and r['parity']<1e-5,r
    b=Batch(body,1536,4)
    seed=range(8101,8105)
    zero=b.evaluate(np.zeros((1536,72),'f'),np.zeros(1536,'i'),seed,2)
    store={'zero':zero[:4]}
    for mode in [2,7]:
        z,h=native(body,n,d[:1],[0],seed,mode)
        store['native'+str(mode)]=z
        store['hash'+str(mode)]=h
    for z in [zero,store['native2'],store['native7']]:
        assert (z[...,2]==1).all() and abs(z[...,0]).max()<.01
    r['zero_max_abs_k']=max(float(abs(z[...,0]).max()) for z in [zero,store['native2'],store['native7']])
    r['zero_min_u']=1
    for arm in range(2):
        t=time.monotonic()
        x=b.evaluate(np.repeat(d,4,0),np.full(1536,arm,'i'),seed).reshape(384,4,32)
        sec=time.monotonic()-t
        timing+=sec
        k=x[:,:,0].mean(1)
        store['AB'[arm]]=x.astype('f')
        r['AB'[arm]]=dict(seconds=sec,max_K=k.max(),count=int((k>.05).sum()))
        assert k.max()>.05,r
    for mode in [0,6]:
        z,h=native(body,n,d[:64],[1]*64,seed,mode)
        store['mirror'+str(mode)]=z
        store['digest'+str(mode)]=h
    z=store['mirror0'];sham=store['mirror6']
    assert np.array_equal(z[:,:,:2],sham[:,:,:2]) and np.array_equal(z[:,:,20],sham[:,:,20])
    post=z[:,:,21];pre=z[:,:,20];diff=post-sham[:,:,21]
    r['mirror']=dict(fwd_r=np.median(z[:,:,16]),inv_r=np.median(z[:,:,17]),min_norm=z[:,:,18:20].min(),median_pre=np.median(pre),median_post=np.median(post),median_sham=np.median(sham[:,:,21]),median_paired_excess=np.median(diff),fraction_excess=np.mean(diff>0))
    assert np.median(z[:,:,16:18],axis=(0,1)).min()>.05 and z[:,:,18:20].min()>0
    assert np.median(post)>np.median(pre) and np.median(diff)>0,r
    assert z[:,:,18].max()<=3*np.sqrt(3*n) and z[:,:,19].max()<=3*np.sqrt(9*n)
    np.savez_compressed('raw/'+body+'_gate.npz',**store)
    print(body,r,flush=True)
    summary[body]=r
 summary['projected_minutes']=timing*225/60
 assert 40<=summary['projected_minutes']<=65,summary
 Path('results/gate.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':gate()

"""Gate-only adjudication. Do not promote individual successes over the registered population."""
from protocol import *
import re
def audit():
 code=Path('body.hpp').read_text()
 assert not re.search(r'\b(?:sin|cos|sinf|cosf|hopf|rbf|softmax|nlms|reward|external|morph|channel_id|cut|hand|arm|leg|mode|backprop|cpg)\b',code,re.I)
 assert 'z[31]' not in code and 'n==' not in code
 assert code.count('w=clip(w+')==2 and code.count('cell(')==3
 assert 'cell(obs[m]*io,lag[c],uhat[c],w)' in code and 'cell(prop[c][q]*iu,y[j],pred[j],w)' in code
 assert 'pred[j]=sorted(u,n)*iu' in code and 'R(.5)+sorted(u,n)' in code
 assert code.count('fwd[')==6 and code.count('inv[')==4
 assert code.count('eff[c]')==2
 assert 'inv[' not in code.split('EACH(i,n*12)')[1].split('EACH(i,9*n)')[0]
 assert 'fwd[' not in code.split('EACH(i,9*n)')[1]
 assert 'Body b{}' in Path('native.cpp').read_text() and 'self.state.zero_()' in Path('engine.py').read_text()
 assert samples().dtype==np.float32 and samples().shape==(192,72)
 assert np.all(samples()[:,:40]==phi)
 return True

def unpack(p):
 with np.load(p) as data:return {k:data[k] for k in data}
def domains(x):
 m=np.ones_like(x[...,0]);m[:2]=.5+.5*np.exp(-5*x[:2,...,1])
 v=x[...,2]**3*(x[...,0]*m+.7*x[...,4])
 return np.stack([v[:2].mean((0,-1)),v[2:].mean((0,-1))])
def synergy(s):
 l,h=np.clip(s/np.array([.06,.15]).reshape((2,)+(1,)*(s.ndim-1)),-1,3)
 return .5*(l+h)*np.where(l+h>0,.25+.75*np.sqrt(l.clip(0)*h.clip(0)),1.)
def safe(x,n,w):
 assert np.isfinite(x).all() and not x[...,[28,30]].any()
 assert (x[...,29]==(24000 if n>=16 else 12000)).all()
 peak=x[...,[18,19,22]].reshape(-1,3).max(0)
 assert peak[0]<=24*w and peak[1]<160 and peak[2]<24,peak
 return peak
def parity(p):
 assert set(p)=={'quad','RoundedCube20'}
 assert all(t['external']==0 and t['permutation']<1e-14 and t['units']<.01 and t['parity']<1e-5 for t in p.values()),p
def gate(p=384):
 assert audit()
 src=Path('body.hpp').read_text().replace('r[3]=dq','r[3]=load').replace('sorted(u,n)*iu','sorted(u,n)/std::sqrt(R(n))')
 assert hashlib.sha256(src.encode()).hexdigest()=='84117bdb009dd484357b091429f7da9b4c613dd55e4784651813717202482751'
 par=json.loads(Path('results/parity.json').read_text());parity(par)
 res=dict(pop=p,parity=par,bodies={},static=True)
 xs=[];sec=0
 for name,n in train.items():
    ref=unpack(f'raw/{name}_native.npz')
    gpu=unpack(f'raw/{name}_batch{p}.npz')
    zero=unpack(f'raw/{name}_zero.npz')
    z=np.concatenate([x[k].reshape(-1,32) for x in (zero,ref) for k in ('m2','m7')])
    a=ref['m8'];b=ref['m6']
    assert np.array_equal(a[...,20],b[...,20]) and np.array_equal(a[...,16],b[...,16])
    med=np.median
    diff=a[...,21]-b[...,21]
    x=gpu['x'].astype(float).reshape(2,3,p,2,32);xs.append(x)
    k=x[...,0].mean((1,3))
    sec+=float(gpu['sec'])
    peak=safe(x,n,p*12)
    safe(z,n,2);safe(a,n,1)
    assert np.all(z[:,2]==1) and np.max(abs(z[:,[0,5]]))<.01
    assert med(a[...,16])>.05 and np.isfinite(b).all() and not b[...,[28,29,30]].any()
    res['bodies'][name]=dict(fwd_r=med(a[...,16]),inv_r=med(a[...,17]),pre=med(a[...,20]),post=med(a[...,21]),
        sham=med(b[...,21]),paired=med(diff),positive=int((diff>0).sum()),zero_K=np.max(abs(z[:,0])),zero_mean=np.max(abs(z[:,5])),zero_U=z[:,2].min(),
        torque_checks=int(sum(v[...,29].sum() for v in [a,z,x])),peaks=peak.tolist(),seconds=float(gpu['sec']),
        gpu_B_r=med(x[1,...,16]),gpu_B_inv=med(x[1,...,17]),positive_K=(k>0).sum(1).tolist())
 s=domains(np.stack(xs)).mean(2)
 res.update(positive_S=(s>0).sum(-1).tolist(),joint=(s>0).all(0).sum(-1).tolist(),minutes=sec*75*1.1/60)
 assert (s>0).any(-1).all()
 return res
if __name__=='__main__':
 r=gate()
 if r['minutes']>70:
    subprocess.run([__import__('sys').executable,'gpu_gate.py','256'],check=True)
    r=gate(256)
 assert r['minutes']<=80
 Path('results/gate.json').write_text(json.dumps(r,indent=2)+'\n')
 print(r)

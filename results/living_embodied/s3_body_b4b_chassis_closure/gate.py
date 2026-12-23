"""Gate-only adjudication. Do not promote individual successes over the registered population."""
from protocol import *
import re
def audit():
 code=Path('body.hpp').read_text()
 assert not re.search(r'\b(?:sin|cos|sinf|cosf|hopf|rbf|softmax|nlms|reward|external|morph|channel_id|cut|hand|arm|leg|mode|backprop|cpg|prims|q_sit|q_crouch|q_launch|stop|jump|sit|run)\b',code,re.I)
 assert 'z[31]' not in code and 'n==' not in code
 assert code.count('w=clip(w+')==2 and code.count('cell(')==3
 assert 'cell(obs[c][m]*io[c],lag[c],uhat[c],w)' in code and 'cell(prop[c][q]*iu,y[j],pred[j],w)' in code
 assert 'pred[j]=sorted(u,n)*iu' in code and 'R(.5)+sorted(u,n)' in code
 assert code.count('fwd[')==3 and code.count('inv[')==4
 assert 'eff[' not in code
 assert "prop[C][6],fwd[5][C][6]" in code and "norm2(r,6)" in code and "R(2.5)*p[" in code
 assert all(("std::tanh("+s+")") in code for s in ["dq[c]","load[c]","prevLoad[c]","qnow"])
 assert "posture_b[c]=q_b" in code and "m<30?prevLoad_b:posture_b[c]" in code and "m<30?load_b:q_b" in code
 assert 'inv[' not in code.split('EACH(i,n*30)')[1].split('EACH(i,35*n)')[0]
 assert 'fwd[' not in code.split('EACH(i,35*n)')[1]
 assert 'Body b{}' in Path('native.cpp').read_text() and 'self.state.zero_()' in Path('engine.py').read_text()
 assert samples().dtype==np.float32 and samples().shape==(384,88)
 assert np.all(samples()[:,:40]==phi)
 return True

def unpack(p):
 with np.load(p) as data:return {k:data[k] for k in data}
def safe(x,n,w):
 assert np.isfinite(x).all() and not x[...,[28,30]].any()
 assert (x[...,29]==(24000 if n>=16 else 12000)).all()
 peak=x[...,[18,19,22]].reshape(-1,3).max(0)
 assert peak[0]<=24*w and peak[1]<160 and peak[2]<24,peak
 return peak
def parity(p):
 assert set(p)=={'quad','crawler'}
 assert all(t['external']==0 and t['permutation']==0 and t['units']==0 and t['parity']<1e-5 for t in p.values()),p
def domains(x):
 r=x[...,0]*(.15+.85*np.exp(-12.*x[...,1]))
 b=1+.30*np.tanh(x[...,6].clip(0)/40)+.30*np.tanh(x[...,7].clip(0)/25)
 return (x[...,2]**3*(np.where(r>0,r*b,r)+.75*x[...,4])).mean(-1)
def synergy(s):return s.mean(0)
def gate(p=384):
 assert audit() and p==384
 par=json.loads(Path('results/parity.json').read_text());parity(par)
 res=dict(pop=p,worlds=4,parity=par,bodies={},static=True)
 sec=0
 for name,n in train.items():
    ref=unpack(f'raw/{name}_native.npz')
    gpu=unpack(f'raw/{name}_batch4.npz')
    zero=unpack(f'raw/{name}_zero.npz')
    z=np.concatenate([x[k].reshape(-1,32) for x in (zero,ref) for k in ('m2','m7')])
    a=ref['m8'];b=ref['m6']
    assert np.array_equal(a[...,20],b[...,20]) and np.array_equal(a[...,16],b[...,16])
    x=gpu['x'].astype(float).reshape(2,3,p,4,32)
    k=x.mean(3)[...,[0,6,7]]
    sec+=float(gpu['sec'])
    peak=safe(x,n,p*24)
    safe(z,n,2);safe(a,n,1)
    assert np.all(z[:,2]==1) and np.max(abs(z[:,[0,5]]))<.01
    assert min(np.median(a[...,16]),np.median(x[1,...,16]))>.05 and np.isfinite(b).all() and not b[...,[28,29,30]].any()
    good=(k>[.02,0,0]).all(-1).sum((1,2))
    assert good.min()>0,good
    res['bodies'][name]=dict(native_fwd_r=np.median(a[...,16]),gpu_fwd_r=np.median(x[1,...,16]),gpu_inv_r=np.median(x[1,...,17]),
        zero_K=np.max(abs(z[:,0])),zero_U=z[:,2].min(),joint_pass_AB=good.tolist(),max_K_drop_lift_AB=k.max((1,2)).tolist(),
        torque_checks=int(sum(v[...,29].sum() for v in [a,z,x])),peaks=peak.tolist(),seconds=float(gpu['sec']))
 res.update(minutes=sec*100*1.15/60)
 assert res['minutes']<=55
 return res
if __name__=='__main__':
 r=gate()
 Path('results/gate.json').write_text(json.dumps(r,indent=2)+'\n')
 print(r)

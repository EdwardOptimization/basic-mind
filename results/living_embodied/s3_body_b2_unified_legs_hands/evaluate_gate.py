"""Gate-only adjudication. Do not promote individual successes over the registered population."""
from protocol import *
import re
def audit():
 code=Path('body.hpp').read_text()
 assert not re.search(r'\b(?:sin|cos|sinf|cosf|hopf|rbf|softmax|nlms|reward|external|morph|channel_id|cut|hand|arm|leg|mode|backprop|cpg)\b',code,re.I)
 assert 'z[31]' not in code and 'n==' not in code
 assert code.count('w=clip(w+')==2 and code.count('cell(')==3
 assert 'cell(obs[m]*io,lag[c],uhat[c],w)' in code and 'cell(prop[c][q]*iu,y[j],pred[j],w)' in code
 assert 'pred[j]=sorted(u,n)/std::sqrt(R(n))' in code and 'R(.5)+sorted(u,n)' in code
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
def adjudicate():
 parity=json.loads(Path('results/parity.json').read_text())
 checks={'static':audit(),'fixtures':all(t['external']==0 and t['permutation']<1e-14 and t['units']<.01 and t['parity']<1e-5 for t in parity.values())}
 result={'status':'GATE_0_STOP','evolution_updates':0,'blind':False,'parity':parity,'checks':checks,
 'original_overflow':{'RoundedCube20':'BROADPHASE=4; zero W=2'},'bodies':{}}
 sec=0;ks=[]
 for name,n in train.items():
    ref=unpack(f'raw/{name}_native.npz')
    gpu=unpack(f'raw/{name}_batch192.npz')
    zero=unpack(f'raw/{name}_zero.npz')
    z=np.concatenate([x[k].reshape(-1,32) for x in (zero,ref) for k in ('m2','m7')])
    a=ref['m8'];b=ref['m6']
    assert np.array_equal(a[...,20],b[...,20]) and np.array_equal(a[...,16],b[...,16])
    med=np.median
    diff=a[...,21]-b[...,21]
    x=gpu['x'].astype(float).reshape(2,3,192,2,32)
    k=x[...,0].mean(3)
    ks.append(k)
    sec+=float(gpu['sec'])
    peak=x[..., [18,19,22]].max((0,1,2,3))
    checks[name+'_zero']=bool(np.all(z[:,2]==1) and np.max(abs(z[:,[0,5]]))<.01)
    checks[name+'_forward']=bool(med(a[...,16])>.25)
    checks[name+'_surprise']=bool(med(a[...,21])>med(a[...,20]) and med(diff)>0 and (diff>0).mean()>.5)
    allx=np.concatenate([z,a.reshape(-1,32),x.reshape(-1,32)])
    checks[name+'_physics_retest']=bool(np.isfinite(allx).all() and not allx[:,[28,30]].any() and
        np.all(allx[:,29]==(24000 if n>=16 else 12000)) and peak[0]<=24*2304 and peak[1]<160 and peak[2]<24 and
        not b[...,[28,29,30]].any())
    result['bodies'][name]=dict(fwd_r=med(a[...,16]),fwd_q25_q75=np.percentile(a[...,16],[25,75]).tolist(),
        inv_r=med(a[...,17]),above=int((a[...,16]>.25).sum()),controlled_U=a[...,2].mean(),
        pre=med(a[...,20]),post=med(a[...,21]),sham=med(b[...,21]),paired=med(diff),positive=int((diff>0).sum()),
        zero_max_abs_K=np.max(abs(z[:,0])),zero_max_abs_mean=np.max(abs(z[:,5])),zero_min_U=z[:,2].min(),
        torque_checks=int(allx[:,29].sum()),peak_contacts_constraints_iterations=peak.tolist(),
        zero_W2_peaks=np.maximum(zero['m2'],zero['m7'])[:,[18,19,22]].max(0).tolist(),
        seconds=float(gpu['sec']),gpu_B_r=med(x[1,...,16]),gpu_K_max=k.mean(1).max(1).tolist(),
        gpu_K_pass=(k.mean(1)>.02).sum(1).tolist(),gpu_replica_abs_diff_median=med(abs(k[:,0]-k[:,1])))
 K=np.stack(ks);l=K[:2].mean(0);h=K[2:].mean(0)
 joint=(l.mean(1)>.02)&(h.mean(1)>.02)
 result['samples']=dict(joint_mean=joint.sum(1).tolist(),joint_per_repeat=((l>.02)&(h>.02)).sum(2).tolist(),
  all_four=((K.mean(2)>.02).all(0)).sum(-1).tolist(),legs=(l.mean(1)>.02).sum(1).tolist(),hands=(h.mean(1)>.02).sum(1).tolist())
 checks['joint']=bool(joint.any(1).all())
 result['time_minutes_192_padded']=sec*1.1
 checks['time']=sec*1.1<=80
 result['failed']=[k for k,v in checks.items() if not v]
 assert result['failed']
 return result
if __name__=='__main__':
 s=adjudicate()
 Path('results/gate.json').write_text(json.dumps(s,indent=2)+'\n')
 print(s['failed'])

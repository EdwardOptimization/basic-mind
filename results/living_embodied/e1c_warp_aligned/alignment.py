import sim, gpu, numpy as np, ctypes as ct, json, hashlib
from pathlib import Path
def reference_gene():
 p=Path('../e1b_fixed_evodna/raw/candidate.npz')
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 assert h=='9b24325689e674c9d4dc225839c631fe77e2308e108407308d4e7f51969cf7af'
 d=np.load(p)['dna']
 assert d.shape==(52,) and d.dtype==np.float32
 return d,h
def run(save=False):
 d,h=reference_gene()
 seed=17
 w,g,n=sim.weather([seed],16500)
 dna=d.astype('d'); st=np.zeros((16500,39),'f');cpu=np.empty((16500,441),'f')
 raw=np.fromfile("raw/net.bin","f")
 def ptrs(*a):return [ct.c_void_p(i.ctypes.data) for i in a]
 sim.lib.stimulus(*ptrs(w,g,n,dna,st))
 ct.CDLL('./align.so').reference(*ptrs(raw,dna,st,n,cpu))
 cuda=gpu.align(d,st,gpu.events([seed],16500)[0])
 prod=np.empty_like(cpu);sim.lib.production_reference(*ptrs(raw,dna,st,n,prod))
 diff=abs(prod-cuda)
 scalar=float(abs(cpu-cuda).max());assert scalar<1e-5
 peaks=np.stack([np.max(diff[:,:8],1),diff[:,8],*[np.max(diff[:,j::3],1) for j in (9,10,11)]],1)
 mx=dict(zip(('action','gate','w','s1','s2'),map(float,peaks.max(0))))
 res=dict(scalar_cpp_max_abs_diff=scalar,seed=seed,sha256=h,stimulus_sha256=hashlib.sha256(st.tobytes()+n.tobytes()).hexdigest(),frames=len(st),elements=cpu.size,active=int((cpu[:,8]>0).sum()),max_abs_diff=float(diff.max()),by_field=mx)
 print(res,flush=True)
 assert np.isfinite(diff).all() and res['active']>0 and np.all(abs(cpu[:,9:]).max(0).reshape(-1,3).max(0)>0)
 if save:
  np.save('raw/errors.npy',peaks)
  Path('results/alignment_audit.json').write_text(json.dumps(res,indent=2))
 assert res['max_abs_diff']<1e-5
 return res,peaks
if __name__=='__main__':run(True)

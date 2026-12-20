from evaluate import *
import re,ast

def readcsv(f):
 with open('results/'+f+'.csv') as fd:return list(csv.DictReader(fd))
def values(rows,k):return np.array([float(x[k]) for x in rows])
def source_check():
 cpp=P('brain.cpp').read_text()
 controller=cpp[:cpp.index('struct World')]
 for bad in ['qfrc','actuator','qpos','mj_step','cfg','gear','dead','%35','0.017','seed==','fopen','ifstream']:
  assert bad not in controller
 code=cpp+P('probe.cpp').read_text()
 for f in ['formal.py','engine.py','breed.py','choose.py','evaluate.py','pilot.py','equivalence.py']:
  s=P(f).read_text()
  for node in ast.walk(ast.parse(s)):
   if isinstance(node,ast.ImportFrom):assert node.module not in ('common','synergy_stream')
  code+=s
 assert not re.search(r'healthy_basis|synergy_stream\.py|\bGate\b|\.backward\(|\bautograd\b|\b(?:svd|eigh)\b|%\s*35|0\.017\b',code,re.I)
 assert set(files)=={str(WARM),str(ENV)}
 for event,args in [('open',(str(ROOT/'healthy_basis.npz'),'r',0)),('import',('synergy_stream',)),('import',('common',))]:
  try:sys.audit(event,*args)
  except (PermissionError,RuntimeError):continue
  raise AssertionError('access guard disabled')
 a=json.loads(P('results/access.json').read_text())
 ref=json.loads(P('results/reference.json').read_text())
 assert a['files']==sorted(files) and a['modules']==[] and a['pid']!=ref['pid']
 assert a['selection']==sha('raw/selection.json')
 return a
def stream_check(dna,log):
 probe=c.CDLL('./probe.so')
 probe.init(pointer(data),blas.scipy_cblas_sgemv64_,c.c_void_p(get(ctx,b'numpy_1.24_ufunc_call_info')))
 err=np.zeros(3);probe.checkrule(pointer(dna),pointer(err))
 tests=np.zeros((4,6))
 for i in range(4):probe.checkstream(pointer(dna),101+i,pointer(log[4*i]),pointer(tests[i]))
 assert max(err)<1e-6 and np.max(tests[:,:5])<1e-6,(err,tests)
 return dict(odd_feedback=err[0],odd_eligibility=err[1],zero_drift=err[2],frozen_Q_changes=tests[:,0].sum(),probe_w_changes=tests[:,1].sum(),health_nonzero_W=tests[:,2].sum(),stream_differences=tests[:,3].sum(),max_Q_orthogonality_error=tests[:,4].max(),explained=tests[:,5].tolist())

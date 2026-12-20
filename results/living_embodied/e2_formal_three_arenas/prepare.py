from pathlib import Path
import hashlib,sys,numpy as np
e=Path('../e1c_warp_aligned')
dna=e/'raw/evo_dna_warp_aligned.npz'
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def frozen():
 assert digest(dna)=='af63a664fe7979c2808523aa8af39e23cdeadb1eeab47c397fc4ce52e706fc8b'
 a=np.load(dna)['dna']
 assert a.shape==(52,) and a.dtype==np.float32 and a.nbytes==208
 return a
def transform():
 s=(e/'core.hpp').read_text()
 return s.replace('N = MOTOR_COUNT, D = 3 * N + 14','N = N_ACT, D = N_OBS').replace('64','PRED_WIDTH')
def convert():
 d={};exec((e/'weights.py').read_text(),d)
 w=d['load']()
 a=np.load('raw/warm_hex12.npz')
 for name,items in [('quad',[*w['actor'].values(),*w['pred'].values(),w['scale'],w['err']]),('hex12',[a[k+str(i)] for k in ('actor','pred') for i in range(6)]+[a['scale'],a['err']])]:
  yield name,b''.join(v.astype('<f').tobytes() for v in items)
if __name__=='__main__':
 frozen()
 if sys.argv[1]=='code':
  Path('core.hpp').write_text(transform())
  s=(e/'sim.py').read_text()
  Path('prior.py').write_text('import numpy as np\n'+s[s.index('def decode'):s.index('def weather')])
  s=(e/'native.cpp').read_text()
  Path('world.hpp').write_text(s[s.index('struct World'):s.index('  double step(')]+ '};\n')
  Path('ref.cpp').write_text(s[:s.index('extern "C" double bench')]+ '#include "../e1c_warp_aligned/core.hpp"\n'+s[s.index('extern "C" void production_reference'):])
 else:
  for name,data in convert():Path('raw/'+name+'.bin').write_bytes(data)

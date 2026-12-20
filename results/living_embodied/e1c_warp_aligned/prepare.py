import types, weights
from pathlib import Path
q=types.ModuleType("quad")
exec(Path("../l1e_lowdim_synergy_stream/quad_env.py").read_text(),vars(q))
Path("raw/quad.xml").write_text(q.xml())
w=weights.load()
with open('raw/net.bin','wb') as f:
 for v in [*w['actor'].values(),*w['pred'].values(),w['scale'],w['err']]: v.astype('<f').tofile(f)

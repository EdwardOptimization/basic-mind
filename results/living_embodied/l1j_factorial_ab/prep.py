from guard import *
seen=install()
import numpy as np, hashlib, torch,runpy
assert hashlib.sha256(WARM.read_bytes()).hexdigest()==SHA
d=torch.load(WARM,map_location='cpu',weights_only=True)
np.concatenate([x.numpy().reshape(-1) for x in (*d['actor'].values(),*d['pred'].values(),d['scale'],d['err'])]).astype('f').tofile('raw/model.bin')
pathlib.Path('raw/quad.xml').write_text(runpy.run_path(str(EXT/'quad_env.py'))['xml']())
print(seen)

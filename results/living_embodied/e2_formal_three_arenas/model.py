from pathlib import Path
import mujoco as mj
assert mj.__version__=='4.2.0'
s=Path('../l1e_lowdim_synergy_stream/quad_env.py').read_text().split('class Quad:')[0]
exec(s)
Path('raw/quad.xml').write_text(xml())
exec(s.replace('(-1, -1), (-1, 1)', '(0, -1), (0, 1), (-1, -1), (-1, 1)').replace('Quad8','Hex12'))
Path('raw/hex12.xml').write_text(xml())
for n,name in [(8,'quad'),(12,'hex12')]:
 m=mj.MjModel.from_xml_path(f'raw/{name}.xml')
 d=mj.MjData(m);mj.mj_forward(m,d)
 print(n,m.nu,d.ncon,m.opt.cone)
 assert m.nu==n and d.ncon==0

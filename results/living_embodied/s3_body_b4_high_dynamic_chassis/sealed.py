from pathlib import Path
import math,xml.etree.ElementTree as ET
import mujoco as mj,numpy as np
bodies=dict(quad=8,crawler=6,hex=12)
def model(name,kind):
    root=ET.parse('raw/'+name+'.xml')
    if kind=='heavy':
        geom=root.find('worldbody/body/geom')
        geom.set('mass',str(float(geom.get('mass'))*2.5))
    else:
        t=math.radians(10)
        root.find('option').set('gravity',f'{9.81*math.sin(t)} 0 {-9.81*math.cos(t)}')
    return ET.tostring(root.getroot())
def check():
    for name,n in bodies.items():
        base=mj.MjModel.from_xml_path('raw/'+name+'.xml')
        assert base.nu==n and base.opt.cone==1
        for kind in ('heavy','slope'):
            path='raw/'+name+'_'+kind+'.xml'
            assert Path(path).read_bytes()==model(name,kind)
            m=mj.MjModel.from_xml_path(path)
            for attr in ['body_mass','body_inertia']:
                expected=getattr(base,attr).copy()
                if kind=='heavy':expected[1]*=2.5
                np.testing.assert_allclose(getattr(m,attr),expected,atol=1e-14,rtol=1e-14)
            g=m.opt.gravity
            assert abs(np.linalg.norm(g)-9.81)<1e-12 and abs(math.degrees(math.atan2(g[0],-g[2]))-(10 if kind=='slope' else 0))<1e-12
if __name__=='__main__':
    import exam
    exam.authorize()
    for name in bodies:
        for kind in ('heavy','slope'):
            with open('raw/'+name+'_'+kind+'.xml','xb') as f:f.write(model(name,kind))
    check()

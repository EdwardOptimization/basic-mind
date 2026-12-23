from select_b1 import *
import xml.etree.ElementTree as ET
import shutil,mujoco as mj
def checkmodel(name):
 a,b=[mj.MjModel.from_xml_path('raw/'+name+s+'.xml') for s in ('','_heavy')]
 assert a.nu=={'quad':8,'crawler':6,'hex':12}[name]
 for key in ['body_mass','body_inertia']:
    expected=getattr(a,key).copy()
    expected[1]*=2.5
    np.testing.assert_allclose(getattr(b,key),expected,rtol=1e-14,atol=0)
if __name__=='__main__':
 clearance()
 shutil.copyfile('../s3b1_isomorphic_streamblock_3d/raw/hex.xml','raw/hex.xml')
 for b in ['quad','crawler','hex']:
    root=ET.parse('raw/'+b+'.xml')
    box=root.find('worldbody/body/geom')
    box.set('mass',str(float(box.get('mass'))*2.5))
    root.write('raw/'+b+'_heavy.xml')
    checkmodel(b)
 for n in [16,24]:
    f=f'hand{n}.xml'
    shutil.copyfile('../s2h2_dexhand_balanced_3axis/raw/'+f,'raw/'+f)
 manifest('models.sha256',['models.py','exam.py','analysis.py']+sorted(Path('raw').glob('*.xml')))

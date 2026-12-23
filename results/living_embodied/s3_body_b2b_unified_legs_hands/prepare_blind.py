from exam import release
release()
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
xml=ET.parse('raw/source_sphere.xml')
for geom in xml.findall('./worldbody/body[@name="object"]/geom'):
 geom.set('mass',str(1.5*float(geom.get('mass'))))
xml.write('raw/Sphere24.xml')
assert abs(mj.MjModel.from_xml_path('raw/Sphere24.xml').body_mass[1]-.09)<1e-12

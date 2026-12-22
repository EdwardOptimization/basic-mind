from hands import *
from pathlib import Path
import json
def seal():
    root=Path('sealed')
    root.mkdir()
    result=[]
    with open('sealed_blind.sha256','x') as f:
        for o,n in [(o,24) for o in objects]+[('UnseenBlock',n) for n in [16,20,24]]:
            p=root/f'{o}{n}.xml'
            p.write_text(xml(n,o))
            m=mj.MjModel.from_xml_path(str(p));d=mj.MjData(m)
            mj.mj_step(m,d)
            assert d.ncon==0 and not d.warning.number.any()
            result.append(dict(steps=1,contacts=0,warnings=0))
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p,sep='  ',file=f)
            p.chmod(0o444)
    root.chmod(0o555)
    Path('sealed_blind.sha256').chmod(0o444)
    Path('results/static.json').write_text(json.dumps(result))
if __name__=='__main__':seal()

import runtime,hashlib,json
from hands import xml,mj
from pathlib import Path
assert not Path('sealed_blind.sha256').exists()
out={}
with open('sealed_blind.sha256','x') as f:
    for n,heavy in [(24,False),(16,True),(20,True),(24,True)]:
        p=Path('raw')/('hand%d%s.xml'%(n,'_90' if heavy else ''))
        body=xml(n)
        if heavy:body=body.replace('mass=".0456"','mass=".0684"').replace('mass=".0024"','mass=".0036"')
        with p.open('x') as w:w.write(body)
        m=mj.MjModel.from_xml_path(str(p))
        d=mj.MjData(m)
        mj.mj_step(m,d)
        assert d.ncon==0 and not d.warning.number.any()
        out[p.name]=dict(steps=1,contacts=0,penetration=False,warnings=0)
        f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n')
        p.chmod(0o444)
Path('sealed_blind.sha256').chmod(0o444)
with open('results/static.json','x') as f:json.dump(out,f)

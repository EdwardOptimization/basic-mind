import runtime,hashlib,json
from hands import save,mj
from pathlib import Path
assert not Path('hand24.sha256').exists()
p=save(24)
m=mj.MjModel.from_xml_path(str(p))
d=mj.MjData(m)
mj.mj_step(m,d)
with open('hand24.sha256','x') as f:f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  raw/hand24.xml\n')
p.chmod(0o444)
Path("hand24.sha256").chmod(0o444)
r=dict(steps=1,nu=m.nu,nv=m.nv,contacts=d.ncon,penetration=bool(any(d.contact.dist<0)),warnings=sum(map(int,d.warning.number)))
with open('results/static.json','x') as f:json.dump(r,f)
print(r)
assert r['nu']==24 and r['nv']==30 and not r['penetration'] and not r['warnings']

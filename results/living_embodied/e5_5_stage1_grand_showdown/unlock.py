from run import *
import json
for name in ['inputs','runtime','locked','frozen','exam']:check(name)
base='../e2_formal_three_arenas/'
files=[base+'raw/'+s for s in ('hex12.xml','hex12.bin','masks.json')]
for f in files:
 line=sha(f)+'  ./'+f[len(base):]
 subprocess.run(['grep','-Fxq',line,base+'checksums.sha256'],check=True)
j=json.loads(Path(files[2]).read_text())
assert j['hex12']==[1,3,5,7]
p='results/transfer.json'
Path(p).write_text(json.dumps(dict(xml=files[0],bin=files[1],mask=sum(1<<i for i in j['hex12']),joints=j['hex12'],frozen_sha256=sha('frozen.sha256')),indent=2))
with open('transfer.sha256','x') as fp:
 for f in files+[p,'exam.py','unlock.py','exam.sha256']:print(sha(f),f,sep='  ',file=fp)
assert lib(12)

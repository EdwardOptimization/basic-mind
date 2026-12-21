import json
from analyze import read
from pathlib import Path
a=json.loads(Path('results/summary.json').read_text())
for r in a['groups']:
    print(r['arm'],r['test'],r['success'],r.get('stable','-'),round(r['P'],2),round(r['PZ'],2),'falls',r['falls'],'prefix',r['prefix_falls'],'late',r.get('delay_late',0),r.get('upr_late',0),'p99',round(r['p99'],5))
print(a['decision'])
for r in read('per_seed'):
    if float(r['prefix_low'])<=0:print(r['arm'],r['seed'],r['test'],r['first_fall_ms'],r['first_gate_ms'])

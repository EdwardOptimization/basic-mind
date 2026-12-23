import runtime,csv,json
from pathlib import Path
import numpy as np
log=json.loads(Path('results/timing.json').read_text())
g=len(log['gens'])
print(log['finish'],g,g*16384,'lives',round(log['evolution_s']/60,2),'min',round(log['evolution_s']/g*1.5,2),'min projected')
p=np.array([v['peaks'] for x in log['gens'] for v in x['batch']])
print('peaks',p.max(0))
rows=list(csv.DictReader(open('results/evolution.csv')))
for a in 'ABCD':
    z=[r for r in rows if r['arm']==a and int(r['gen'])>g-5]
    print(a,'score last 5 per repeat',*[round(np.mean([float(t['score']) for t in z if int(t['rep'])==i]),6) for i in range(2)])

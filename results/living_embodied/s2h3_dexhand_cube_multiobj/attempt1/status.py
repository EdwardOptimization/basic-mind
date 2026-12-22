import runtime,json,csv,numpy as np
from pathlib import Path
s=json.loads(Path('results/timing.json').read_text())
w=s['gens'];g=len(w)
p=np.array([v['peaks'] for b in w for v in b['batch']])
rows=list(csv.DictReader(open('results/evolution.csv')))
a=np.array([float(v['score']) for v in rows]).reshape(-1,4,2).mean(-1)
print('g',g,'minutes',round(s['evolution_s']/60,2),'ETA min',round(s['evolution_s']/g*(120-g)/60,1),'peaks',p.max(0),'arm last5',a[-5:].mean(0).round(5))

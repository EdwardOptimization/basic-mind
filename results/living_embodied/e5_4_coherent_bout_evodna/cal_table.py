from common import *
import json
def tabulate():
 t=[]
 for p in sorted(Path('results').glob('cal_*.json'),key=lambda f:f.stat().st_mtime):
  z=json.loads(p.read_text())
  delays=[v['delay'] for v in z if v['up'] and v['delay']>=0]
  gain=[v['active'] for v in z if v['test']=='gain']
  t.append(dict(key=p.stem,prefix_falls=sum(not v['prefix'] for v in z),opens=sum(v['opens'] for v in z),inactive=sum(v['prefix'] and not v['active'] for v in z),gain_min=min(gain),gain_mean=np.mean(gain),up_repairs=len(delays),late=sum(j>200 for j in delays),max_ms=max(delays)))
 with open('results/calibration.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(t[0]));w.writeheader();w.writerows(t)
 return t
if __name__=='__main__':tabulate()

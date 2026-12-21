import numpy as np
import csv
from pathlib import Path
def trends():
    a=np.genfromtxt('results/bptt.csv',delimiter=',',names=True)
    assert len(a)==1200 and np.isfinite(a.tolist()).all()
    rows=[]
    for i in range(0,1200,100):
        b=a[i:i+100]
        for n in (8,6,0):
            c=b[b['n']==n] if n else b
            rows.append(dict(start=i+1,end=i+100,n=n,**{k:c[k].mean() for k in a.dtype.names[2:]}))
    with open('results/bptt_trends.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows[:3]+rows[-3:]:print(r)
if __name__=='__main__':trends()

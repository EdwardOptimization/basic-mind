import runtime,csv,json
import numpy as np
from pathlib import Path
def progress():
    rows=list(csv.DictReader(open('results/evolution.csv')))
    names=['U','X1','Y1','Z1','K_p1','X2','Y2','Z2','K_p2','active','score','best','seconds']
    arr=np.array([[float(r[k]) for k in names] for r in rows]).reshape(-1,4,2,len(names))
    count=len(arr)
    print('g',count,'avg seconds',arr[...,12].mean(),'ETA min',(120-count)*arr[...,12].mean()/60)
    for k in [*range(10,count,20),count]:
        a=arr[max(0,k-5):k].mean((0,2))
        print('end',k,'score',a[:,10].round(4),'P2',a[:,5:8].mean(0).round(4),'U',a[:,0].round(4))
    print('peak',np.max([r['peaks'] for g in json.load(open('results/timing.json'))['gens'] for r in g['batch']],0))
if __name__=='__main__':progress()

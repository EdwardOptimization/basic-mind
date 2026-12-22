import runtime,json,numpy as np,csv
from pathlib import Path
from pipeline import filename,arms,check,dump
check('champion','frozen','blind')
out={}
for a in 'CD':
    ids=[arms.index(a+s) for s in ['4','8','','32','64']]
    g=float(np.load('raw/arm'+a+'.npz')['dna'][70])
    out[a]=dict(g70=g,theta=.02+.58*(.5+.5*np.tanh(2*np.tanh(.5*g))),hands={})
    for n in (16,20,24):
        rows=[]
        for i in ids:
            with np.load(filename(True,n,i)) as f:
                rows.append((f['metrics'][:,:96],f['sha'][:,:3],f['series'][:,:96]))
        out[a]['hands'][n]=dict(active_max=[int(v[2][...,0].max()) for v in rows],
          active_min=[int(v[2][...,0].min()) for v in rows],
          identical_to_M4=[sum((r[1]==rows[0][1]).all((1,2)).astype(int)).item() for r in rows],
          max_abs_metric_delta=[float(np.max(abs(r[0]-rows[0][0]))) for r in rows])
dump('results/capacity_audit.json',out)

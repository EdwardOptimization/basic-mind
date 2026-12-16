"""Historical calibration record. Not linked by the primary experiment driver."""
from pathlib import Path
import sys,hashlib,re
import numpy as np
from evolve import start,select,POP,WORLDS
from stats import csvtext
from pin import SRC,OUT,sha
from preflight import TRAIN

STEPS=(1,3,11,16,25,28,30,35)
HIST=OUT/'calibration'
def inputs(k):
    if k==35:return OUT/'development/mature.npz',OUT/'development/progress.log'
    return HIST/f'draft{k}.npz',HIST/f'draft{k}.log'

def collect(temporary):
    import shutil,difflib
    HIST.mkdir(exist_ok=False)
    for k in STEPS[:-1]:
        tar,log=inputs(k)
        shutil.copyfile(temporary/f'dev{k}.log',log)
        with np.load(temporary/f'm{k}.npz',allow_pickle=False) as z:
            np.savez_compressed(tar,**dict(z))
        lines=[]
        for name in TRAIN+['mature.py']:
            file=temporary/f'v{k}'/name
            if name=='poisson.inc' or not file.exists():continue
            lines+=difflib.unified_diff((SRC/name).read_text().splitlines(True),file.read_text().splitlines(True),
                                    fromfile='final/'+name,tofile=f'draft{k}/'+name,n=2)
        (HIST/f'from_final_to_{k}.diff').write_text(''.join(lines))
        src=temporary/f'v{k}'/'world2d.hpp'
        (HIST/f'parameters_{k}.txt').write_text(''.join(r for r in src.read_text().splitlines(True)
                                           if 'HARD=' in r or 's.calories=' in r))
    (HIST/'summary.csv').write_text(summary())

def summary():
    rows=[]
    for k in STEPS:
        tar,log=inputs(k)
        z=np.load(tar,allow_pickle=False)
        pop,totals=z['pop'],z['totals']
        site=int(log.read_text().split()[0])
        assert (100<=site<=106) and len(pop)==len(totals) and len(pop)>=96
        x=start(site)
        for i,t in enumerate(totals):
            assert np.array_equal(x,pop[i])
            x=select(x,t[:,0],i,site)
        lines=(SRC/'world2d.hpp' if k==35 else HIST/f'parameters_{k}.txt').read_text()
        names=('HARD','POISON','BURN')
        c={key:int(re.search(key+r'=(\d+)',lines).group(1)) for key in names}
        c['W2'],c['W3']=map(int,re.search(r'mode==2\?(\d+):\(k.mode==3\?(\d+):HARD',lines).groups())
        row=dict(revision=k,site=site,epochs=len(pop),births=len(pop)*POP*WORLDS,**c)
        for g,m in [(0,'head'),(-1,'end')]:
            r=totals[g].mean(0)/WORLDS
            row.update({m+'_'+a:float(r[b]) for a,b in [('R',0),('opening',3),('terminal_N',6),('acid',8)]})
        row.update(pop_digest=hashlib.sha256(pop.tobytes()).hexdigest(),ledger_digest=hashlib.sha256(totals.tobytes()).hexdigest())
        rows.append(row)
    return csvtext(rows)
def verify():
    assert (HIST/'summary.csv').read_text()==summary()
if __name__=='__main__':
    if sys.argv[1]=='--archive':collect(Path(sys.argv[2]))
    verify()

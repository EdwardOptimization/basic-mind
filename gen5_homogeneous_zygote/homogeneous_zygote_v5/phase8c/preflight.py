"""Development champion selected on reward alone. No formal addresses or holdout execution."""
from design import *
import json, sys
from evolve import start,select
from pathlib import Path
def dev_select(pop,so):
    # Independent tournament. Same 192 new mixed-reef histories for each finalist.
    ps=pop['pop'][-1];s=pop['totals'][-1,:,0];ii=np.argsort(-s,kind='stable')[:8]
    a=np.stack([tasks(ps[k],1119010000,192,[3,4]) for k in ii])
    o=evaluate(so,a,threads=16)['R'].reshape(8,192)
    return ps[ii[o.sum(1).argmax()]],o,ii
def dev_plan(g):
    return dict(scales=np.stack([tasks(g,1119100000,512,m,caps=(16,64,256))[0] for m in (0,2,3,4)]),
                solo=tasks(g,1119110000,512,[3,4])[0,0],
                pvp=tasks(g,1119120000,512,[3,4],4)[0,0])
def screen(so,path,folder):
    folder.mkdir(exist_ok=True,parents=True)
    z=np.load(path)
    g,o,ii=dev_select(z,so)
    print('dev runoff',ii,o.mean(1).round(),flush=True)
    g.tofile(folder/'dev.bin')
    plans=dev_plan(g)
    y,seconds=simulate(so,plans,16)
    np.savez_compressed(folder/'assay.npz',runoff=o,ids=ii,**y)
    print('seconds',seconds)
    for m,row in zip((0,2,3,4),y['scales']):
        print('W',m,'R',row['R'].mean(1).round(1),'hard',row['hard'].mean(1),'N',row['cell_ticks'].mean(1)/768,'peak',row['peak'].max(1))
    for k in ('solo','pvp'):
        a=y[k];b=a[a['alive']>0]
        print(k,len(b),a['R'].mean(),[(v,b['first_'+v].sum(),b[v].sum()-b['first_'+v].sum()) for v in ('hard','acid')])


def judge(a):
    from inference import change,growth,holm,test
    rows=change("solo",a["solo"])+change("pvp",a["pvp"])+growth("W4",a["scales"][-1],"scaling")
    for name in ("solo","pvp"):
        b=a[name]
        rows.append(test(name+"/opening_rate","opening_rate",(b["hard"]-2*b["first_hard"])*b["alive"],1/384))
    holm(rows)
    n=a['scales']['cell_ticks'][:,-1].mean(1)/768
    pe=int(a['scales'][-1,-1]['peak'].max())
    return dict(passed=bool(all(e['pass'] for e in rows) and n[-1]>=96 and pe>=140 and n[0]<10),
                tests=rows,n768_W0_W2_W3_W4=n.tolist(),W4_peak=pe)

if __name__=='__main__':screen(sys.argv[1],sys.argv[2],Path(sys.argv[3]))

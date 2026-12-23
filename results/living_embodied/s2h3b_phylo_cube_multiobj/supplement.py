from pipeline import *
from analysis import write
def export():
    unlock()
    log=json.loads(Path('results/timing.json').read_text())
    sel=json.loads(Path('results/selection.json').read_text())
    scores=np.array(sel['scores'])
    origin=np.load('raw/evolution.npz')['origin']
    rows=[];rep=[];hist=[]
    for g in range(1,91):
        with np.load(f'raw/g{g:02}.npz') as f:
            sig=f['sigma'];h=f['hist'];y=fitness(h)
            hist.append(y.mean(2))
            for a,r in np.ndindex(4,2):
                s=sig[a,r];lo,hi=(.08,.55) if a<2 else (.04,.35)
                rows.append(dict(gen=g,arm=arms[a],rep=r,sigma_min=s.min(),sigma_avg=s.mean(),sigma_max=s.max(),floor=int((s==lo).sum()),ceil=int((s==hi).sum()),U=h[:,a,r,:,0].mean()))
    write('sigma',rows)
    hist=np.array(hist)
    rows=[]
    for a,r in np.ndindex(4,2):
        q=scores[a,4*r:4*r+4]
        rep.append(dict(arm=arms[a],rep=r,g1=hist[0,a,r],g86_90=hist[-5:,a,r].mean(),g90=hist[-1,a,r],health_best=q.max(),best_id=q.argmax()+4*r))
        for j,metric in enumerate(q):
            idx=r*4+j
            rows.append(dict(arm=arms[a],rep=r,id=idx,kind='mean' if j<3 else 'individual',g=[50,70,90,origin[a,r,0]][j],individual=origin[a,r,1] if j==3 else '',health=metric,champion=int(idx==sel['ids'][a])))
    write('candidates',rows);write('repeats',rep)
    peaks=np.array([b['peaks'] for g in log['gens'] for b in g['batch']])
    gate={}
    for stage in ['math','fp64_math','champion_math','fp64_champion_math']:
        m=json.loads(Path('results/'+stage+'.json').read_text())
        gate[stage]={k:max(t[k] for t in m) for k in ['perm','gpu_perm','v_all_state','max_action','scale','spread']}
    dump('results/audit.json',dict(gates=gate,train_peaks=peaks.max(0).tolist(),lives=sum(b['W'] for g in log['gens'] for b in g['batch']),seconds=log['evolution_s'],anchor_sha256=SHA))
if __name__=='__main__':export()

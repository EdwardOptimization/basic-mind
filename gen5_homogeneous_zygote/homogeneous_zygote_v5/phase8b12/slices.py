"""Descriptive selection dissection. Only the exact canary and runoff
receipts are expanded. No holdout rollout, new seed or alternative ranking.
"""
import hashlib
import json
import sys
import tempfile
import numpy as np
from pedigree import SEL, OUT, STATS, WORLDS, GENS, POP, hostlib, trial, prepare, schedule, read_files
from stats import ACTIONS, REPORT, split, csv_bytes

LABELS = ['Natural-B','Unicell-Evo']
SAMPLES = list(range(0,256,32))+[255]
FILE = OUT/'selection_slices.npz'

def audit(save=False):
    runs,_=read_files()
    data=json.loads((SEL/'GENOMES.json').read_text())
    with np.load(FILE,allow_pickle=False) as result:
        samples=result['canary'];final=result['runoff']
    def agree(rows,reference):
        assert rows.dtype==np.int32
        for a,b in zip(rows,reference):
            assert hashlib.sha256(a.tobytes()).digest()==np.array(b,'u1').tobytes()
    assert samples.shape==(9,2,8,192,len(STATS)) and final.shape==(2,512,32,len(STATS))
    assert final.sum(1).tolist()==data['runoff_ledger']
    agree(final,data['runoff_hashes'][0])
    for g,x in zip(SAMPLES,samples):
        agree(x,runs[4]['samples'][g])
    canaries=[];board=[];alleles=[]
    for j,arm in enumerate(LABELS):
        for g,x in zip(SAMPLES,samples):
            panel=schedule(4,g)[1][:8,0,1]
            for mode in (0,2,3):
                z=x[j,panel==mode].reshape(-1,len(STATS))
                canaries.append(dict(arm=arm,gen=g,mode=mode,n=len(z),positive=int((z[:,0]>0).sum()),
                    sum_R=int(z[:,0].sum()),**dict(zip(STATS,z.mean(0)))))
        panel=schedule(0,GENS,32,512)[1][:,0,1]
        for k in range(32):
            row=int(data['candidate_rows'][j][k]);dna=runs[k//4]['pop'][-1,j,row].view('i1')
            z=final[j,:,k];rim=z[panel>=2]
            prizes=[int(z[panel==m,0].sum()) for m in range(4)]
            board.append(dict(arm=arm,id=k,island=k//4,row=row,chosen=int(k==data['winners'][['DNA_B.bin','DNA_Unicell.bin'][j]]['index']),
                g6=dna[6],g7=dna[7],g14=dna[14],g52=dna[52],g66=dna[66],
                total=sum(prizes),sparse=prizes[0],shallow=prizes[1],medium=prizes[2],high=prizes[3],
                reef_profit=int((rim[:,0]>0).sum()),reef_alive=int((rim[:,10]>0).sum()),
                reef_opens=int(rim[:,3].sum()),reef_ruptures=int(rim[:,8].sum())))
        for a,b in ((0,1),(1,32),(32,64),(64,128),(128,192),(192,256)):
            pop=np.stack([p['pop'][a:b,j] for p in runs]).view('i1')
            inc=np.stack([p['totals'][a:b,j,:,0] for p in runs])
            idx=np.argsort(-inc,axis=2,kind='stable')[:,:,:32]
            top=np.take_along_axis(pop,idx[...,None],axis=2)
            for label,v in [('all',pop),('top32',top)]:
                keys=[0,6,7,8,14,20,26,30,48,49,52,54,66]
                alleles.append(dict(arm=arm,from_gen=a,to_gen=b-1,scope=label,rows=v[...,0].size,
                    drive_disabled=float(np.mean(v[...,14]==-128)),
                    anabolic_negative=float(np.mean(v[...,52]<0)),
                    **{f'mean_g{i}':float(v[...,i].mean()) for i in keys}))
    ledgers=split(np.memmap(OUT/'ledger.bin',REPORT,'r')); reach=[];growth=[]
    for panel in ('solo','pvp','sparse','low','medium','high'):
        r=ledgers[panel]
        for j in ([0,3,4,5,6,7,10,11,12,16] if panel in ('solo','pvp') else range(6)):
            x=r[j]
            def fraction(a,b):
                n=x[b].sum()
                return float(x[a].sum()/n) if n else None
            reach.append(dict(panel=panel,arm=ACTIONS[j] if panel in ('solo','pvp') else str(1<<j),
                  n=len(x),survival=x['alive'].mean(),median_life=np.median(x['steps']),
                  alive192=int(x['timeline'][:,4,0].sum()),alive384=int(x['timeline'][:,8,0].sum()),
                  N_life_mean=float(np.mean(x['cell_ticks']/x['steps'])),N_all_768=float(x['cell_ticks'].mean()/768),
                  mean_pool_when_alive=fraction('cell_ticks','steps'),
                  muscle_access=fraction('graph_neurons','graph_steps'),optic_access=fraction('graph_users','graph_all'),
                  three_path_snapshots=int(x['graph_three'].sum()),all_snapshots=int(x['graph_steps'].sum()),
                  three_access=fraction('graph_three','graph_steps'),
                  ever_three_path=int(sum(x['graph_three']>0)),opponent_dw=int(x['graph_reversals'].sum()),
                  shell_dw_higher=int(x['graph_sufficient'].sum()),
                  acid_crossings=int(x['acid'].sum()),after_sour=int(x['after_sour_burst'].sum()),
                  open_count=int(x['hard'].sum()),sum_R=int(x['R'].sum())))
            if panel in ('sparse','low','medium','high') and j==5:
                for k in range(17):
                    step=x['timeline'][:,k,:];ok=step[:,0]>0
                    growth.append(dict(panel=panel,tick=k*48,alive=int(ok.sum()),
                        mean_N_alive=step[ok,1].mean() if ok.any() else None,mean_N_zero_dead=step[:,1].mean(),
                        mean_energy=step[:,3].mean(),mean_cumulative_shells=step[:,5].mean()))
    for name,table in [('selection_samples.csv',canaries),('finalists.csv',board),
                       ('alleles.csv',alleles),('reachability.csv',reach),('retention.csv',growth)]:
        dest=OUT/name;buf=csv_bytes(table)
        if save:
            with dest.open('xb') as f:f.write(buf)
        assert dest.read_bytes()==buf,name
    print("Cross-checked archived habitat slices against both sets of SHA-256 ledger digests")

if __name__=='__main__':audit('--write' in sys.argv)

"""Read-only replay of the locked experiment. Rebuild native code under tmp/."""
import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
interpreter=str(Path.cwd()/'../../../.venvs/gpu_physics/bin/python')
if not os.path.samefile(sys.prefix,Path(interpreter).parent.parent):
    os.execv(interpreter,[interpreter,'-B','-u','verify.py'])
import runtime
import numpy as np
import csv,json,hashlib,subprocess
import pipeline as p
import analysis as ana

def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))

def equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(a.shape,b.shape,a.dtype,b.dtype)

def pgpe():
    from train import PGPE
    evo=np.load('raw/evolution.npz')
    hist=evo['hist']
    assert hist.shape==(75,4,4,2,256,2,4) and np.isfinite(hist).all() and hist[...,3].min()>=.70
    tape=ana.read('timing')
    assert len(tape['gens'])==75 and 'RTX 5080' in tape['device']
    pg=PGPE()
    equal(pg.mean,np.load('raw/gen0.npy'))
    assert not pg.mean[:2,:,70:].any() and not pg.mean[...,71].any()
    for a in range(1,4):equal(pg.mean[0,:,:70],pg.mean[a,:,:70])
    extra=[np.random.Generator(np.random.PCG64(61000+i)) for i in range(2)]
    equal(pg.mean[2,:,68:71],np.stack([x.normal(0,.35,3) for x in extra]))
    log=rows('evolution')
    assert len(log)==600
    means=evo['means']
    for g,(v,t) in enumerate(zip(hist,tape['gens']),1):
        assert t['gen']==g and t['L']==180
        for k,n,j in [('quad',12288,48),('crawler',4096,40)]:
            count,contacts,efc,err,checks,bad,flags=t[k]
            assert count==n and contacts<=6*n and efc<=j and err==bad==checks==0
        assert t['torque_checks']==([65536,32768] if g in (1,75) else [])
        dna=pg.draw(g)
        assert not dna[...,71].any() and not dna[:2,...,70].any()
        for a in range(1,4):equal(pg.z[0,...,:70],pg.z[a,...,:70])
        equal(pg.z[2,:,:128,68:71],np.stack([x.normal(size=(128,3)) for x in extra]))
        equal(pg.z[2],pg.z[3])
        u,k,s,atp=np.moveaxis(v.astype(float),-1,0)
        scores=(2*u+2*k).mean((0,4))
        for a,r in np.ndindex(4,2):
            row=log[8*(g-1)+2*a+r]
            y=scores[a,r]
            assert [row['gen'],row['arm'],row['rep'],row['L']]==[str(g),'ABCD'[a],str(r),'180']
            assert int(row['champion_draw'])==y.argmax()
            gold=dict(search_sigma=pg.sigma,mean_sigma=np.sqrt(s[:,a,r].mean()),champion_sigma=np.sqrt(s[:,a,r,y.argmax()].mean()),
                      mean=y.mean(),best=y.max(),U=u[:,a,r].mean(),K=k[:,a,r].mean(),ATP=atp[:,a,r].mean(),
                      ATP_active=(atp[:,a,r]-.70).mean(),K_per_ATP=(k[:,a,r]/atp[:,a,r]).mean(),seconds=t['seconds'],Msteps_s=t['Msteps_s'])
            for key,z in gold.items():assert abs(float(row[key])-z)<1e-13,(g,a,r,key)
        pg.update(g,scores)
        equal(pg.mean,means[g-1])
    equal(pg.panel,evo['candidates'])
    equal(pg.origin,evo['origin'])
    print('PGPE replay from all stored world scores OK',flush=True)

def wilcoxon():
    # Independent implementation: exact integer midranks, one-sided subset counts.
    src=rows('paired_seeds')
    target=rows('paired_holm')
    assert len(src)==416 and len(target)==130
    ms='imit_cos imit_rel_err imit_rel_pass imit_yaw_cos early_K_rel Crawler6_imit_cos Hex12_imit_cos Hex12_imit_rel_pass waypoint_pass sum_p2'.split()
    keys=['LocalGate main effect','PowerGrow main effect','Interaction','B - A','D - C','D - A','B - B_NoPlastic','D - D_NoPlastic','D - D_WrongDemo','D_M32 - D_M8','D_M32 - D','C_M32 - C_M8','(D_M32 - D_M8) - (C_M32 - C_M8)']
    ps=[]
    for m in ms:
        unit={'imit_rel_pass':40,'Hex12_imit_rel_pass':8,'waypoint_pass':5}.get(m)
        vals={(r['group'],int(r['seed'])):float(r[m]) for r in src}
        for j,key in enumerate(keys):
            ds=[]
            for s in range(8101,8133):
                v=[vals[a,s] for a in 'A B C D C-M8 C-M32 D-M8 D-M32 A-NoPlastic B-NoPlastic D-NoPlastic D-WrongDemo D-DoubleScale'.split()]
                if unit:v=[round(z*unit) for z in v]
                a,b,c,d,e,f,h,i,_,l,o,w,_=v
                ds.append([((b+d)-(a+c))/2,((c+d)-(a+b))/2,((d-c)-(b-a))/2,b-a,d-c,d-a,b-l,d-o,d-w,i-h,i-d,f-e,(i-h)-(f-e)][j]/(unit or 1))
            ds=[x for x in ds if x]
            mag=sorted(map(abs,ds))
            ranks=[2*mag.index(abs(x))+mag.count(abs(x))+1 for x in ds]
            pos=sum(r for r,x in zip(ranks,ds) if x>0)
            neg=sum(ranks)-pos
            cnt=[1]+[0]*min(pos,neg)
            for r in ranks:
                for t in range(len(cnt)-1,r-1,-1):cnt[t]+=cnt[t-r]
            prob=min(1.,2*sum(cnt)/(1<<len(ds)))
            z=target[len(ps)]
            assert (z['metric'],z['contrast'])==(m,key)
            assert (int(z['nonzero']),float(z['Wplus']),float(z['Wminus']),float(z['p_exact']))==(len(ds),pos/2,neg/2,prob)
            ps.append(prob)
    for i,prob in enumerate(ps):
        adj=min(1.,max((130-k)*x for k,x in enumerate(sorted(ps)) if x<=prob))
        assert adj==float(target[i]['p_holm']) and int(target[i]['reject'])==int(adj<=.05)
    print('independent 130 exact Wilcoxon and global Holm OK')

def replay():
    lib=p.compile_native('replay')
    for exam in [False,True]:
        tag='blind' if exam else 'selection'
        data=np.load('raw/'+tag+'.npz')
        old=ana.read(tag)
        genes=p.blindgenes() if exam else p.panel()
        scores,rec,probe,stats,traces,series=p.run(lib,exam,genes)
        for key in ['n','checks','sha','trajectories']:assert stats[key]==old[key],(tag,key)
        assert max(np.max(v) for v in old['p99_ms'].values())<.2
        equal(scores,data['scores'])
        equal(traces if exam else traces[...,:1,:],data['traces'])
        if not exam:
            assert stats['n']==1024 and not stats['checks']
            values=(2*scores[...,0]+2*scores[...,1]).mean((-2,-1))
            win=values.argmax(1)
            for a,g in enumerate(p.loadgenes()):
                equal(g,genes[a,win[a]])
                assert win[a]==int(np.load(f'raw/arm{"ABCD"[a]}.npz')['index'])
                assert p.digest(g) in Path('LOCK.md').read_text()
            sel=rows('selection')
            assert len(sel)==32
            for a,c in np.ndindex(4,8):
                row=sel[a*8+c]
                assert int(row['index'])==c and row['arm']=='ABCD'[a]
                assert float(row['score'])==values[a,c] and (c==win[a])==bool(int(row['frozen']))
        else:
            assert stats['n']==2080 and stats['checks']==13*32*10*200*(240+40+24+30+12)
            equal(probe,data['probe'])
            equal(series,data['series'])
            # Capacity intervention can affect observed behavior only upon recruitment.
            for i,j in [(4,5),(2,5),(3,7)]:
                equal(traces[i],traces[j])
            assert (traces[6]!=traces[7]).any(-1).sum((0,1)).tolist()==[10,9,9,9,9]
            assert (probe[7,...,79]>8).sum()==10 and probe[7,...,79].max()==10
            assert probe[5,...,79].max()==6
            assert (traces[3]!=traces[12]).any(-1).all()
            ana.tables(rec,probe,np.load('raw/demos_test.npz')['s_other'],True)
        print(tag,'all trajectory and aggregate SHA256 matched',flush=True)

def main():
    assert __debug__
    p.check('initial','sources','training','demos','pre','native','frozen','champion','stage2','checksums')
    root=Path('../s2i1b_cross_morph_relmatch')
    for item in ['demos.sha256','raw/demos_train.npz','raw/demos_test.npz','raw/quad.xml','raw/crawler.xml','raw/hex12.xml']:
        assert Path(item).read_bytes()==(root/item).read_bytes()
    assert Path('reference.hpp').read_bytes()==(root/'brain.hpp').read_bytes()
    pgpe()
    import gates
    for stage in ['pre','champion']:
        old=ana.read(stage)
        new=gates.gates(stage=='champion')
        for d in (old,new):
            assert d['passed'] and not d['failures']
            del d['utc']
        assert old==new
        print(stage,'all gates matched',flush=True)
    replay()
    wilcoxon()
    assert ana.audit()==json.loads(Path('results/audit.json').read_text())
    assert ana.audit()['raw_bytes']<35000000
    assert ana.spectrum()==json.loads(Path('results/micro_rnn_spectrum.json').read_text())
    p.check('checksums')
    print('S2-I2 PASS | PGPE 75 | native selection 1024 | blind 2080 | clones 8320 | exact tests 130')
if __name__=='__main__':main()

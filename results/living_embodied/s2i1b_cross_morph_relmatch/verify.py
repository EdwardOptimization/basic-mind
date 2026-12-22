"""Fail closed on a failed preregistered gate. Rebuild and compare in memory."""
import runtime
import independent as ind
import csv, json, ctypes as ct
from pathlib import Path
import numpy as np
import analysis as an
import pipeline as p
from train import PGPE
import gates
from scale_audit import audit as scale_audit
from dynamics import spectrum

def same(a,b):
    assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()

def readonly_check(champ):
    lib=ct.CDLL(str(runtime.ROOT/'tmp/gates.so'))
    ptr=gates.ptr
    dna=p.loadgenes() if champ else [PGPE().mean[a,a%2].astype('f') for a in range(4)]
    for n in (6,8,12):
        x=gates.fixture(n)
        x[128:,66:]=0
        labels=np.array([7,8,6],'i')
        for a,g in enumerate(dna):
            out=np.zeros((256,52))
            lib.tracebrain(a,n,256,ptr(g),ptr(x),ptr(out),ptr(labels),0)
            assert (out[128:,12]==0).all() and np.isfinite(out).all()
            if a<2:lib.reference(a,n,256,ptr(g),ptr(x))
    print('CPU adapt=false/plastic=false assertions passed, all arms and widths')

def gpu_readonly(champ):
    dna=np.stack(p.loadgenes()) if champ else np.stack([PGPE().mean[i,i%2] for i in range(4)]).astype('f')
    for n in (6,8,12):
        brain=gates.Brain(4,n,'B')
        brain.birth(dna,np.arange(4))
        def frozen():
            return tuple(a.tobytes() for a in [brain.agc.numpy(),brain.cen.numpy(),
                brain.osc.numpy()[:,[2,4]],brain.syn.numpy(),brain.ch.numpy()[7],brain.h.numpy()[:2]])
        def broadcast(x):return np.repeat(x[:,None],4,1).astype('f')
        for t,v in enumerate(gates.fixture(n)):
            if t==128:state=frozen()
            brain.cmd.assign(broadcast(v[62:67]))
            brain.x.assign(broadcast(v[:3*n+14]))
            brain.eps.assign(broadcast(v[50:50+n]))
            brain.flags.assign(np.repeat(np.array([[t<128],[t<128],[1]],'i'),4,1))
            brain.tick()
            if t>=128:assert frozen()==state
        assert not brain.h.numpy()[9].any()
    print('GPU frozen variables unchanged at every read-only tick')

def replay_gate(champ):
    name='champion' if champ else 'pre'
    saved=an.read(name)
    fresh=gates.gates(champ)
    for d in [saved,fresh]:d.pop('utc')
    assert fresh==saved
    readonly_check(champ)
    ind.scale_check(fresh,gates.fixture)
    gpu_readonly(champ)
    with open('results/unit_scaling.csv') as f:
        rows=[r for r in csv.DictReader(f) if r['stage']==name]
    targets=[(a,z) for a,arm in fresh['arms'].items() for z in arm['scaling']]
    assert len(rows)==len(targets)==168
    for row,(a,z) in zip(rows,targets):
        assert row['arm']==a and all(row[k]==str(v) for k,v in z.items())
    if not champ:
        r=scale_audit()
        assert json.loads(Path('results/scale_audit.json').read_text())==r
        print('Independent teacher f maximum',max(v['error'] for v in r))
    if not fresh['passed'] or fresh['failures']:
        print('BLOCKED',name, json.dumps(fresh['failures']))
        raise SystemExit(1)

def replay_pgpe():
    d=np.load('raw/evolution.npz')
    pg=PGPE()
    same(pg.mean,np.load('raw/gen0.npy'))
    hist=d['hist']
    assert hist.shape==(75,4,4,2,256,2,4) and np.isfinite(hist).all()
    log=an.read('timing')
    assert len(log['gens'])==75 and 'RTX 5080' in log['device']
    with open('results/evolution.csv') as f:rows=list(csv.DictReader(f))
    assert len(rows)==600
    for i,H in enumerate(hist):
        g=i+1
        info=log['gens'][i]
        assert info['gen']==g and info['L']==180
        assert info['torque_checks']==([65536,32768] if g in (1,75) else [])
        pg.draw(g)
        assert (pg.z==pg.z[:1]).all()
        u,k,energy,atp=np.moveaxis(H.astype('d'),-1,0)
        assert np.min(atp)>=.70 and np.min(energy)>=0
        for kind,size in [('quad',12288),('crawler',4096)]:
            world,contacts,constraints,errors,checks,torque,_=info[kind]
            assert world==size and errors==checks==torque==0
            assert contacts<=6*size and constraints<=(48 if kind=='quad' else 40)
        scores=(2*u+2*k).mean((0,4))
        predicted=ind.check_gradient(scores,pg.z,pg,g)
        same(predicted,d['means'][i])
        pg.update(g,scores)
        same(pg.mean,d['means'][i])
        for a,r in np.ndindex(4,2):
            row=rows[i*8+2*a+r]
            assert (int(row['gen']),row['arm'],int(row['rep']))==(g,'ABCD'[a],r)
            assert float(row['mean'])==scores[a,r].mean() and float(row['best'])==scores[a,r].max()
    same(pg.panel,d['candidates'])
    same(pg.origin,d['origin'])
    print('PASS 75 PGPE updates, 1228800 stored lives, Gen 0 and candidate panel bitwise identical')
    return pg.panel.reshape(4,8,72)

def replay_native(lib,exam,genes):
    name='blind' if exam else 'selection'
    saved=np.load('raw/'+name+'.npz')
    stats=an.read(name)
    scores,rec,probe,new,traces,series=p.run(lib,exam,genes)
    for key in ['n','checks','sha','trajectories']:assert stats[key]==new[key]
    assert scores[...,4].min()>=.70
    assert max(np.max(x) for x in stats['p99_ms'].values())<.2
    same(saved['scores'],scores)
    print('PASS byte comparison, native trajectories',name, int(np.prod(saved['traces'].shape[:-1])))
    same(saved['traces'],traces if exam else traces[...,:1,:])
    assert new['n']==(1920 if exam else 1024)
    if not exam:
        val=(2*scores[...,0]+2*scores[...,1]).mean((-2,-1))
        with open('results/selection.csv') as f:rows=list(csv.DictReader(f))
        assert len(rows)==32
        for i,row in enumerate(rows):
            a,j=divmod(i,8)
            assert float(row['score'])==val[a,j] and int(row['frozen'])==int(val[a].argmax()==j)
        for a,j in enumerate(val.argmax(1)):
            same(p.loadgenes()[a],genes[a,j])
            assert p.digest(genes[a,j]) in Path('LOCK.md').read_text()
        return
    same(saved['probe'],probe)
    same(saved['series'],series)
    assert stats['checks']==12*32*10*200*(240+40+24+30+12)
    demos=np.load('raw/demos_test.npz')['s_other']
    seed=an.tables(rec,probe,demos,True)
    ind.inspect_probe(probe,demos,seed)
    return seed

def independent_dp(x):
    values=[float(v) for v in x if v]
    mag=sorted(map(abs,values))
    ranks={v:2*mag.index(v)+mag.count(v)+1 for v in set(mag)}
    distribution={0:1}
    observed=0
    for v in values:
        r=ranks[abs(v)]
        observed+=r if v>0 else -r
        new={}
        for total,n in distribution.items():
            for h in (total-r,total+r):new[h]=new.get(h,0)+n
        distribution=new
    return sum(n for s,n in distribution.items() if abs(s)>=abs(observed))/2**len(values)

def independent_holm(seed):
    values=[]
    for m in an.metrics:
        g=seed[m]
        if m in an.units:g=np.rint(g*an.units[m]).astype(int)
        a,b,c,d=g[:4]
        ds=[(c+d)-(a+b),(b+d)-(a+c),(d-c)-(b-a),c-a,b-a,d-a,d-c,d-g[5],d-g[7],g[9]-g[8],g[11]-g[10],g[9]-d]
        values.extend(independent_dp(d) for d in ds)
    with open('results/paired_holm.csv') as f:rows=list(csv.DictReader(f))
    assert len(values)==len(rows)==120
    adj=0.
    for j,i in enumerate(sorted(range(120),key=values.__getitem__)):
        adj=min(1.,max(adj,(120-j)*values[i]))
        assert values[i]==float(rows[i]['p_exact']) and adj==float(rows[i]['p_holm'])
        assert int(rows[i]['reject'])==int(adj<=.05)

def main():
    assert __debug__ and Path.cwd()==runtime.ROOT
    p.check('checksums')
    from datetime import datetime as dt
    stamp=lambda x:dt.fromisoformat(x.replace('Z','+00:00'))
    stages=[Path('LOCK.initial.md').read_text().strip().splitlines()[-1],
            an.read('pre')['utc'],an.read('timing')['start'],an.read('timing')['finish'],
            an.read('selection')['start'],an.read('selection')['finish'],
            Path('LOCK.md').read_text().strip().splitlines()[-1],
            an.read('champion')['utc'],an.read('blind')['start'],an.read('blind')['finish']]
    assert list(map(stamp,stages))==sorted(map(stamp,stages))
    print('PASS time ordering and manifests')
    ind.check_source()
    p.check('demos','initial','sources','training','native')
    lib=p.compile_native('independent')
    replay_gate(False)
    p.check('pre','frozen','champion')
    replay_gate(True)
    genes=replay_pgpe()
    replay_native(lib,False,genes)
    p.check('stage2')
    seed=replay_native(lib,True,p.blindgenes())
    independent_holm(seed)
    from robustness import diagnostics
    diagnostics(True)
    print('PASS 120 signed-rank tests and simultaneous Holm correction')
    assert an.audit()==json.loads(Path('results/audit.json').read_text())
    assert spectrum()==json.loads(Path('results/micro_rnn_spectrum.json').read_text())
    assert an.audit()['raw_bytes']<35000000
    print('PASS audit, spectra, summaries and complete CSV reconstruction')
    p.check('checksums')
    print('PASS S2-I1b')

if __name__=='__main__':main()

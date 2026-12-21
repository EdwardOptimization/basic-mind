"""Reconstruct the complete candidate arrays from independent rank and update calculations."""
import numpy as np
import csv
def calibration(rep=0):
    suffix=str(rep) if rep else ''
    tag='calibration'+suffix
    arms=['2B-repeat'+suffix] if rep else ['2B-Calibrated','Random-2B-Calibrated']
    start=np.stack([np.load('raw/'+k+'.npz')['dna'] for k in ['MetaEvoDNA-2B','Random-2B'][:len(arms)]])
    stop=np.stack([np.load('raw/'+k+'.npz')['dna'] for k in arms])
    assert np.array_equal(start[:,:-12],stop[:,:-12])
    assert not start[:,-12:].any() and np.all(stop[:,-12:]!=0)
    if not rep:
        assert np.array_equal(start[0,:21],start[1,:21])
        assert all(np.linalg.norm(start[0,a:b]-start[1,a:b])>0 for a,b in [(21,549),(549,650)])
    with open(f'results/{tag}.csv') as f:rows=list(csv.DictReader(f))
    assert len(rows)==8192*len(arms)
    lookup={(r['arm'],int(r['gen']),int(r['candidate']),r['test']):r for r in rows}
    assert len(lookup)==len(rows)
    scales=np.array([.68,.23,.28,.46,.48,.32,.33,.42,.42,.6,.5,.55])
    center=np.zeros((len(arms),12)); velocity=center.copy();width=center+.26
    fields='healthy awake storm pre pure caps low repair_ms torque silent checks pure_active'.split()
    torque_checks=0
    for gen in range(32):
        chk=np.load(f'raw/{tag}_{gen:02}.npz')
        metrics=chk['metrics'];candidate=chk['dna']
        assert np.isfinite(metrics).all() and np.isfinite(candidate).all()
        assert (candidate[:,:,:650]==start[:,None,:650]).all()
        draws=np.random.default_rng([1004+rep,gen]).normal(size=(32,12))
        eps=np.vstack((draws,-draws))
        for i,arm in enumerate(arms):
            expected=(np.clip(center[i]+eps*width[i],-2,2)*scales).astype('f')
            assert np.array_equal(expected,candidate[i,:,-12:])
            ranking=[]
            for j in range(64):
                infractions=0;total=0.
                for k,test in enumerate(['front','rear','gain','crawler']):
                    r=lookup[arm,gen,j,test]
                    mask=[10,160,0,[10,2,40,32,10,8,40,32][gen%8]][k]
                    assert int(r['seed'])==1001+(gen+8*k)%32 and int(r['mask'])==mask
                    assert np.array_equal([float(r[f]) for f in fields],metrics[i,j,k])
                    assert float(r['torque'])==float(r['silent'])==0
                    assert float(r['checks'])==(54000 if k==3 else 48000)*mask.bit_count()
                    torque_checks+=int(float(r['checks']))
                    assert np.array_equal(np.array([r['c'+str(a)] for a in range(12)],'f'),expected[j])
                    infractions+=int(float(r['storm'])+float(r['awake'])>0)+int(float(r['repair_ms'])>200)
                    if float(r['low'])>0:total+=float(r['pure'])+2*float(r['caps'])+float(r['pre'])/4
                ranking.append((infractions,-total/4,j))
            for rank,(bad,score,j) in enumerate(sorted(ranking),1):
                for test in ['front','rear','gain','crawler']:
                    r=lookup[arm,gen,j,test]
                    assert int(r['rank'])==rank and int(r['loss'])==bad and abs(float(r['fitness'])+score)<1e-9
            elite=eps[[r[-1] for r in sorted(ranking)[:8]]]
            w=np.log(8.5/np.arange(1,9));w/=w.sum()
            h=w@elite
            v=velocity[i]*.76+h*(.056/max(1e-10,np.linalg.norm(h)))
            v*=min(1.,.15/np.linalg.norm(v))
            center[i]=np.clip(center[i]+v,-1.25,1.25);velocity[i]=v
            width[i]=np.clip(width[i]*np.exp(.05*np.clip(w@(elite**2-1),-1,1)-.008),.06,.4)
    assert np.array_equal(stop[:,-12:],(center*scales).astype('f'))
    return dict(lives=len(rows),calibrated=12,core_frozen=True,torque_checks=torque_checks,arms=arms)

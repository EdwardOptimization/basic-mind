"""Rebuild every parent draw from stored thermal ledgers. No island physics repeated."""
from evolve import *
from pin import SRC,OUT,dump,sha
from protocol import check
import csv,io,sys
SEL=OUT/'selection'
DNAS=['DNA_'+k+'.bin' for k in ARMS]
def read(p):return json.loads(p.read_text())
def csvtext(rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=rows[0],lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return s.getvalue()
def get(d,i):
    with np.load(SEL/d/f'island_{i}.npz',allow_pickle=False) as f:
        z={k:f[k] for k in FIELDS}
    for k,v in FIELDS.items():
        assert z[k].shape==(GENS,*v) and z[k].dtype==TYPES[k]
    return z
def evidence():
    check()
    l,c=[read(SEL/d/'receipt.json') for d in ['local','cloud']]
    assert l['sites']==[1,2,3] and c['sites']==[4] and l['worker']==c['worker']=='evaluate'
    assert not (SEL/'cpu').exists()
    assert sorted(f.name for f in SEL.glob('*/*.npz'))==[f'island_{i}.npz' for i in range(1,5)]
    probe=read(OUT/'fixtures.json')
    h=read(OUT/'logs/transport.json')
    for k,v in h.items():
        path=SEL/'cloud'/Path(k).name if k.startswith('cloud/') or k=='evolution.log' else SRC/k
        assert sha(path)==v
    sec={}
    for label,e in zip(['RTX5080','A100'],[l,c]):
        assert [i[0] for i in e['ticks']]==list(range(GENS))
        sec[label]=e['utc_end']-e['utc_start']
    sec['overlap']=min(l['utc_end'],c['utc_end'])-max(l['utc_start'],c['utc_start'])
    assert sec['overlap']>0
    finals=[];rows=[];steps=np.zeros(5,'i8')
    for site in range(1,5):
        z=get('cloud' if site==4 else 'local',site)
        x=np.stack([start(site)]*5)
        for g in range(GENS):
            assert np.array_equal(x,z['pop'][g]),(site,g)
            b=z['totals'][g]
            assert b[:, :,0].min()>=0 and np.all(b[3,:,6]==WORLDS)
            assert np.all(b[:,:,6]<=np.array(CAPS)[:,None]*WORLDS)
            assert np.all((b[:,:,1]>0)&(b[:,:,1]<=WORLDS*768))
            e=z['energy'][g]
            assert np.array_equal(e.sum(-1),b[:,:,0]) and np.all(e>=0)
            assert not np.any(e[[0,3,4],:,1]) and not np.any(e[1,:,0])
            steps+=b[:,:,1].sum(1)
            for a,name in enumerate(ARMS):
                rows.append(dict(site=site,generation=g,arm=name,tidal_sum=int(e[a,:,0].sum()),reef_sum=int(e[a,:,1].sum()),scored_sum=int(fitness(e)[a].sum()),positive=int((b[a,:,0]>0).sum()),best=int(b[a,:,0].max()),**dict(zip(STATS,b[a].mean(0)/WORLDS))))
            x=generation(x,e,g,site)
        top=np.argsort(-fitness(e),axis=1,kind='stable')[:,:8]
        finals.append(z['pop'][-1][np.arange(5)[:,None],top])
    n=SITES*POP*WORLDS*GENS
    return np.concatenate(finals,axis=1),dict(arms=list(ARMS),cap=list(CAPS),generations=GENS,worlds=WORLDS,sites=SITES,
        births_per_arm=n,scored=n*5,live_steps=steps.tolist(),seconds=sec,probes=probe,
        disjoint=True,shared_islands=0,cpu_islands=0,selection_repeats=0,
        runoff_births=5*32*64,shards=dict(local=l['sites'],cloud=c['sites'])),rows

def resolve(y):
    assert np.array_equal(y[:,:,:,0],np.maximum(0,y[:,:,:,10]-41000))
    parts=split_energy(y,GENS)
    totals=fitness(parts)
    indices=totals.argmax(1)
    return indices,dict(worlds=64,reef_unit=REEF_UNIT,parts=parts.tolist(),scores=totals.tolist(),picks=indices.tolist(),worker='RTX5080',ledger=digest(y.tobytes()))
def cross(tmp):
    final,info,rows=evidence()
    lib=libs(tmp)
    with (SEL/'RUNOFF_STARTED.json').open('x') as f:json.dump(dict(utc=time.time(),parents=digest(final.tobytes())),f)
    y=assess(lib,[final],[1],GENS,64)[0]
    idx,info['runoff']=resolve(y)
    with (SEL/'runoff.npz').open('xb') as f:np.savez_compressed(f,final=final,y=y)
    with (SEL/'trajectory.csv').open('x') as f:f.write(csvtext(rows))
    for j,name in enumerate(DNAS):
        with (OUT/name).open('xb') as f:f.write(final[j,idx[j]].tobytes())
    dump(SEL/'verification.json',info,True)
    print(info['seconds'],idx,y[np.arange(5),:,:,0].mean(1)[np.arange(5),idx])
def validate():
    final,info,rows=evidence()
    assert read(SEL/'RUNOFF_STARTED.json')['parents']==digest(final.tobytes())
    assert (SEL/'trajectory.csv').read_text()==csvtext(rows)
    with np.load(SEL/'runoff.npz',allow_pickle=False) as z:
        assert np.array_equal(z['final'],final)
        idx,info['runoff']=resolve(z['y'])
    assert info==read(SEL/'verification.json')
    for j,name in enumerate(DNAS):assert (OUT/name).read_bytes()==final[j,idx[j]].tobytes()
    return info
if __name__=='__main__':cross(sys.argv[1])

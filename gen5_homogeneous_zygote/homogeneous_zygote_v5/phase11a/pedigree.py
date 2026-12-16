"""Rebuild every parent draw from stored thermal ledgers. No island physics repeated."""
from evolve import *
from pin import SRC,OUT,dump,sha
from protocol import check
import csv,io,sys
SEL=OUT/'selection'
ALLN=['DNA_'+k+'.bin' for k in ARMS]
DNAS=ALLN+[f'Island{i}.bin' for i in range(1,9)]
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
    assert l['sites']==[1,2,3,4,5] and c['sites']==[6,7,8] and l['worker']==c['worker']=='evaluate'
    assert not (SEL/'cpu').exists()
    assert sorted(f.name for f in SEL.glob('*/*.npz'))==[f'island_{i}.npz' for i in range(1,9)]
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
    finals=[];rows=[];steps=np.zeros(6,'i8')
    for site in range(1,9):
        z=get('cloud' if site>5 else 'local',site)
        x=np.stack([start(site)]*6)
        for g in range(GENS):
            assert np.array_equal(x,z['pop'][g]),(site,g)
            b=z['totals'][g]
            assert b[:, :,0].min()>=0 and np.all(b[4,:,6]==WORLDS)
            assert np.all(b[:,:,6]<=np.array(CAPS)[:,None]*WORLDS)
            assert np.all((b[:,:,1]>0)&(b[:,:,1]<=WORLDS*768))
            e=z['energy'][g]
            assert np.array_equal(e.sum(-1),b[:,:,0]) and np.all(e>=0)
            steps+=b[:,:,1].sum(1)
            for a,name in enumerate(ARMS):
                rows.append(dict(site=site,generation=g,arm=name,first_two_sum=int(e[a,:,0].sum()),last_two_sum=int(e[a,:,1].sum()),scored_sum=int(fitness(e)[a].sum()),positive=int((b[a,:,0]>0).sum()),best=int(b[a,:,0].max()),**dict(zip(STATS,b[a].mean(0)/WORLDS))))
            x=generation(x,e,g,site)
        top=np.argsort(-fitness(e),axis=1,kind='stable')[:,:4]
        finals.append(z['pop'][-1][np.arange(6)[:,None],top])
    n=SITES*POP*WORLDS*GENS
    return np.concatenate(finals,axis=1),dict(arms=list(ARMS),cap=list(CAPS),generations=GENS,worlds=WORLDS,sites=SITES,
        births_per_arm=n,scored=n*6,live_steps=steps.tolist(),seconds=sec,probes=probe,
        disjoint=True,shared_islands=0,cpu_islands=0,selection_repeats=0,
        runoff_births=6*40*32,shards=dict(local=l['sites'],cloud=c['sites'])),rows

def tournament(ll,bank,round_id):
    # Groups of four with balanced seat rotation. Island-local first stage.
    n=bank.shape[1]
    assert n==(32,8)[round_id]
    ledger=np.empty((6,32,n,14),np.int32)
    args=np.empty((32,n//4,5),np.int32)
    order=np.empty((32,n),np.int32)
    for w in range(32):
        key=1612000000+round_id*1000+w
        # Opponents change in the inter-island comparison, never during training.
        row=np.arange(n)
        if round_id:row=np.argsort(rand(key-w%4,n),kind='stable')
        order[w]=np.roll(row.reshape(-1,4),w%4,axis=1).ravel()
        args[w,:,0]=key;args[w,:,1]=1+(w//4+w)%4
        args[w,:,2]=key^0x142343
    for a,cap in enumerate(CAPS):
        z=args.copy();z[:,:,3]=cap;z[:,:,4]=int(a not in (2,3))
        if a in (2,3):z[:,:,1]=(3+np.arange(32)%2)[:,None]
        d=bank[a][order].reshape(-1,80)
        raw=trial(ll[2 if a==5 else int(a in (1,3))],'evaluate',d,z.reshape(-1,5))
        ledger[a,np.arange(32)[:,None],order]=raw.reshape(32,n,14)
    return ledger
def resolve(bank,ledger):
    assert np.array_equal(ledger[:,:,:,0],np.maximum(0,ledger[:,:,:,10]-41000))
    assert np.all(ledger[...,6]==1+ledger[...,4]-ledger[...,5])
    assert (ledger[...,6]<=np.array(CAPS)[:,None,None]).all()
    n=bank.shape[1]
    score=ledger[:,:,:,0].sum(1,dtype='i8')
    q=4 if n==32 else 8
    picks=score.reshape(6,-1,q).argmax(-1)+np.arange(n//q)[None,:]*q
    return bank[np.arange(6)[:,None],picks],dict(picks=picks.tolist(),totals=score.tolist(),sha256=digest(ledger.tobytes()))
def genomes(winners,primary):
    return dict(zip(DNAS,list(primary[:,0])+list(winners[0])))
def cross(tmp):
    final,info,rows=evidence()
    lib=libs(tmp)
    with (SEL/'RUNOFF_STARTED.json').open('x') as f:json.dump(dict(utc=time.time(),parents=digest(final.tobytes())),f)
    first=tournament(lib,final,0)
    winners,info['within']=resolve(final,first)
    second=tournament(lib,winners,1)
    primary,info['across']=resolve(winners,second)
    with (SEL/'runoff.npz').open('xb') as f:np.savez_compressed(f,final=final,within=first,across=second,winners=winners)
    with (SEL/'trajectory.csv').open('x') as f:f.write(csvtext(rows))
    for name,g in genomes(winners,primary).items():
        with (OUT/name).open('xb') as f:f.write(g.tobytes())
    dump(SEL/'verification.json',info,True)
    print(info['seconds'],info['across']['picks'])
def validate():
    final,info,rows=evidence()
    assert read(SEL/'RUNOFF_STARTED.json')['parents']==digest(final.tobytes())
    assert (SEL/'trajectory.csv').read_text()==csvtext(rows)
    with np.load(SEL/'runoff.npz',allow_pickle=False) as z:
        assert np.array_equal(z['final'],final)
        winners,info['within']=resolve(final,z['within'])
        assert np.array_equal(z['winners'],winners)
        primary,info['across']=resolve(winners,z['across'])
    assert info==read(SEL/'verification.json')
    for name,g in genomes(winners,primary).items():assert (OUT/name).read_bytes()==g.tobytes()
    return info
if __name__=='__main__':cross(sys.argv[1])

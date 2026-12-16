"""Six independent survivor lineages; rowwise reconstruction and replay proofs."""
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
    l,c,r=[read(SEL/d/'receipt.json') for d in ['local','cloud','cpu']]
    assert l['sites']==[1,2,4] and c['sites']==[3,4] and r['sites']==[4] and r['worker']=='cpu'
    assert l['worker']==c['worker']=='evaluate'
    probe=[]
    for t,h in zip(l['tests'],c['tests']):
        entry={k:t[k] for k in ['count','pool_bytes','pool_sha256','sha256','delta']}
        assert all(h[k]==v for k,v in entry.items()) and t['delta']==0
        probe.append(entry)
    assert probe[1]['count']==4096 and len(probe)==3
    h=read(OUT/'logs/transport.json')
    for k,v in h.items():
        path=SEL/'cloud'/Path(k).name if k.startswith('cloud/') or k=='evolution.log' else SRC/k
        assert sha(path)==v
    j=get('local',4)
    for d in ['cpu','cloud']:
        q=get(d,4)
        for k in FIELDS:assert j[k].tobytes()==q[k].tobytes(),(d,k)
    sec={}
    for label,e in zip(['RTX5080','A100','C++17'],[l,c,r]):
        assert [i[0] for i in e['ticks']]==list(range(GENS))
        sec[label]=e['utc_end']-e['utc_start']
    sec['overlap']=min(l['utc_end'],c['utc_end'])-max(l['utc_start'],c['utc_start'])
    assert sec['overlap']>0
    finals=[];rows=[];steps=np.zeros(6,'i8')
    for site in range(1,5):
        z=get('cloud' if site==3 else 'local',site)
        x=np.stack([start(site)]*6)
        for g in range(GENS):
            assert np.array_equal(x,z['pop'][g]),(site,g)
            b=z['totals'][g]
            assert b[:, :,0].min()>=0 and np.all(b[4,:,6]==WORLDS)
            assert np.all(b[:,:,6]<=np.array(CAPS)[:,None]*WORLDS)
            assert np.all((b[:,:,1]>0)&(b[:,:,1]<=WORLDS*768))
            steps+=b[:,:,1].sum(1)
            for a,name in enumerate(ARMS):
                rows.append(dict(site=site,generation=g,arm=name,positive=int((b[a,:,0]>0).sum()),best=int(b[a,:,0].max()),**dict(zip(STATS,b[a].mean(0)/WORLDS))))
            x=generation(x,b,g,site)
        top=np.argsort(-b[:,:,0],axis=1,kind='stable')[:,:8]
        finals.append(z['pop'][-1][np.arange(6)[:,None],top])
    n=SITES*POP*WORLDS*GENS
    return np.concatenate(finals,axis=1),dict(arms=list(ARMS),cap=list(CAPS),generations=GENS,worlds=WORLDS,sites=SITES,
        births_per_arm=n,scored=n*6,live_steps=steps.tolist(),seconds=sec,probes=probe,
        shared=dict(generations=GENS,arm_generations=6*GENS,counted=GENS*WORLDS*POP*6,
                    full_lifetime_digests=6*GENS,three_way_differences=0)),rows

def rerun(final,lib,engine):
    return np.concatenate([one_batch([final],[1],GENS,arms,so,engine,256)[0] for arms,so in zip(BLOCKS,lib)])
def resolve(y):
    totals=y[:,:,:,0].sum(1,dtype=np.int64)
    indices=totals.argmax(1)
    return indices,dict(worlds=256,scores=totals.tolist(),picks=indices.tolist(),delta=0,ledger=digest(y.tobytes()))
def cross(tmp):
    final,info,rows=evidence()
    lib=libs(tmp)
    y=rerun(final,lib,'evaluate');b=rerun(final,lib,'cpu')
    assert np.array_equal(y,b)
    idx,info['runoff']=resolve(y)
    with (SEL/'runoff.npz').open('xb') as f:np.savez_compressed(f,final=final,y=y)
    with (SEL/'trajectory.csv').open('x') as f:f.write(csvtext(rows))
    for j,name in enumerate(DNAS):
        with (OUT/name).open('xb') as f:f.write(final[j,idx[j]].tobytes())
    dump(SEL/'verification.json',info,True)
    print(info['seconds'],idx,y[np.arange(6),:,:,0].mean(1)[np.arange(6),idx])
def validate():
    final,info,rows=evidence()
    assert (SEL/'trajectory.csv').read_text()==csvtext(rows)
    with np.load(SEL/'runoff.npz',allow_pickle=False) as z:
        assert np.array_equal(z['final'],final)
        idx,info['runoff']=resolve(z['y'])
    assert info==read(SEL/'verification.json')
    for j,name in enumerate(DNAS):assert (OUT/name).read_bytes()==final[j,idx[j]].tobytes()
    return info
if __name__=='__main__':cross(sys.argv[1])

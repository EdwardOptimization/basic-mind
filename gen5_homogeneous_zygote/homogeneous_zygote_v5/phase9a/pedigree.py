"""Reconstruct every generation and audit the common fourth island on three backends."""
from evolve import *
from pin import OUT,sha,dump
SEL=OUT/'selection'
ARMS=('Natural-B','MultiScale-A','Unicell-Evo')
DNAS=('DNA_B.bin','DNA_A.bin','DNA_Unicell.bin')
def read_json(p):return json.loads(p.read_text())
def island(which,site):
    with np.load(SEL/which/f'island_{site}.npz',allow_pickle=False) as z:
        r={k:z[k] for k in FIELDS}
        if which=='cloud':assert digest(r['pop'].tobytes())==str(z['pop_hash'])
    for k,shape in FIELDS.items():
        assert r[k].shape==(GENS,*shape) and r[k].dtype==TYPES[k]
    return r

def evidence():
    left=read_json(SEL/'local/receipt.json');right=read_json(SEL/'cloud/receipt.json')
    assert left['sites']==[1,2,4] and right['sites']==[3,4]
    for file,arch in [('local_compile.log','120'),('a100_compile.log','80')]:
        txt=(OUT/'logs'/file).read_text()
        assert '0 bytes spill stores, 0 bytes spill loads' in txt and 'sm_'+arch in txt
    for name in ('sha256','pool_sha256','pool_bytes','count','delta'):
        assert left['probe'][name]==right['probe'][name]
    assert left['probe']['count']==4096 and left['probe']['delta']==0
    seconds={}
    for label,s in zip(('5080','A100'),(left,right)):
        assert len(s['ticks'])==GENS
        assert [t[0] for t in s['ticks']]==list(range(GENS))
        seconds[label]=s['utc_end']-s['utc_start']
    seconds['overlap']=min(left['utc_end'],right['utc_end'])-max(left['utc_start'],right['utc_start'])
    seconds['span']=max(left['utc_end'],right['utc_end'])-min(left['utc_start'],right['utc_start'])
    assert seconds['overlap']>0
    scalar=read_json(SEL/'scalar_4.json')
    z=island('local',4);q=island('cloud',4)
    for k in z:assert z[k].tobytes()==q[k].tobytes()
    assert len(scalar['rows'])==GENS and scalar['replayed']==3*POP*WORLDS*GENS
    for g,row in enumerate(scalar['rows']):
        assert row['g']==g and row['dna']==digest(z['pop'][g].tobytes())
        assert row['totals']==digest(z['totals'][g].tobytes())
        assert row['hashes']==z['ledgers'][g].tobytes().hex()
        assert row['samples']==z['samples'][g].tobytes().hex()
    finals=[];lines=[];actual=np.zeros(3,'i8')
    for site in range(1,SITES+1):
        z=island('cloud' if site==3 else 'local',site)
        p=np.stack([start(site)]*3)
        for g in range(GENS):
            assert np.array_equal(p,z['pop'][g])
            t=z['totals'][g]
            assert np.all(t[:, :, 0]>=0) and np.all(t[2,:,6]==WORLDS)
            assert np.all((t[:,:,1]>0)&(t[:,:,1]<=768*WORLDS))
            actual+=t[:,:,1].sum(1)
            for a,arm in enumerate(ARMS):
                lines.append(dict(island=site,generation=g,arm=arm,positive=int((t[a,:,0]>0).sum()),
                  best=int(t[a,:,0].max()),**dict(zip(STATS,(t[a].mean(0)/WORLDS).tolist()))))
            p=generation(p,t,g,site)
        ii=np.argsort(-t[:,:,0],axis=1,kind='stable')[:,:8]
        finals.append(z['pop'][-1][np.arange(3)[:,None],ii])
    n=POP*WORLDS*SITES*GENS
    return np.concatenate(finals,axis=1),dict(arms=ARMS,worlds=WORLDS,islands=SITES,generations=GENS,population=POP,
        births_per_arm=n,scored=3*n,scheduled_steps_per_arm=n*768,live_steps=actual.tolist(),
        common=dict(site=4,scalar_births=scalar['replayed'],generations=GENS,delta=0,
                    genotype_bytes=z['pop'].nbytes,full_ledger_hashes=3*GENS),
        probes=left['probe'],seconds=seconds),lines

def cross(libname):
    # 32 paired finalists per arm, 256 fresh histories. No holdout worlds here.
    final,ev,lines=evidence()
    import csv,io
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(lines[0]),lineterminator='\n');w.writeheader();w.writerows(lines)
    # A common runoff uses exactly the schedules of the corresponding training arm.
    def run(backend):return assess(ct.CDLL(str(libname)),backend,[final],[0],GENS,True)
    r,h,b=run('evaluate')
    for a,c in zip((r,h,b),run('cpu')):np.testing.assert_array_equal(a,c)
    idx=r[0,:,:,0].argmax(1)
    ev.update(runoff=dict(genes_per_arm=final.shape[1],worlds=256,births_per_arm=32*256,indices=idx.tolist(),delta=0,
                          hashes=h.tobytes().hex(),scores=r[0,:,:,0].tolist()))
    with (SEL/'runoff.npz').open('xb') as f:np.savez_compressed(f,final=final,sums=r,hashes=h,samples=b)
    with (SEL/'trajectory.csv').open('x') as f:f.write(buf.getvalue())
    dump(SEL/'verification.json',ev,True)
    for j,name in enumerate(DNAS):
        with (OUT/name).open('xb') as f:f.write(final[j,idx[j]].tobytes())
    print(json.dumps({k:v for k,v in ev.items() if k not in ('probes','runoff')}))
    print('runoff indices',idx,'R',r[0,np.arange(3),idx,0]/256)

def validate():
    finals,ev,lines=evidence()
    rec=read_json(SEL/'verification.json')
    from stats import csvtext
    assert (SEL/'trajectory.csv').read_text()==csvtext(lines)
    runoff=rec.pop('runoff')
    assert rec==json.loads(json.dumps(ev))
    f=np.load(SEL/'runoff.npz',allow_pickle=False)
    assert np.array_equal(f['final'],finals) and f['hashes'].tobytes().hex()==runoff['hashes']
    assert runoff['delta']==0 and f['sums'][0,:,:,0].tolist()==runoff['scores']
    for j,name in enumerate(DNAS):
        best=int(f['sums'][0,j,:,0].argmax())
        assert best==runoff['indices'][j]
        assert (OUT/name).read_bytes()==finals[j,best].tobytes()
    return ev

def canary(library):
    # One common 32-birth slice in each arm, every seventh generation.
    lib=ct.CDLL(str(library))
    z=island('local',4);n=0
    for g in range(0,GENS,7):
        dna,args,_=prepare([z['pop'][g]],[4],g)
        j=g%WORLDS
        genome=dna.reshape(3,WORLDS,POP,96)[:,j,:32].copy().reshape(-1,96)
        spec=args.reshape(3,WORLDS,POP//4,4)[:,j,:8].copy().reshape(-1,4)
        r=trial(lib,'cpu',genome,spec).reshape(3,32,12)
        for a in range(3):
            assert hashlib.sha256(r[a].tobytes()).digest()==z['samples'][g,a].tobytes()
        n+=96
    return n
if __name__=='__main__':cross(sys.argv[1])

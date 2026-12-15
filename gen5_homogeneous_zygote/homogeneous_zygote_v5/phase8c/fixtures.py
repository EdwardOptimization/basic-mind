"""Recompute preflight decisions from development receipts. Never opens the held-out panel."""
from pin import SRC,OUT,sha,dump
from preflight import judge
from evolve import start,select
from ast_gate import audit
import numpy as np
from pathlib import Path
import json,sys
D=OUT/'development'

def parse_latency(s):
    rows=[]
    for line in s.strip().splitlines():
        z=list(map(int,line.split()))
        rows.append(dict(zip('stress samples N_max median_ns p95_ns p99_ns checksum'.split(),z,strict=True)))
    assert len(rows)==2 and rows[1]['N_max']==256 and all(r['p95_ns']<1500000 and r['samples']>1000 for r in rows)
    return rows

def reef(raw):
    z=raw[:81920];a=raw[81920:].reshape(52,512,15)
    b=a[:,:,0].mean(1)
    out=dict(blind_n=len(z),mean_R=float(z[:,0].mean()),positive=int((z[:,0]>0).sum()),
             double_R=int(((z[:,0]>0)&(z[:,3]>=2)).sum()))
    assert len(z)==81920 and out['mean_R']<20 and out['double_R']==0
    for i,name in enumerate(['solo','pvp']):
        tr=b[6*i:6*i+6]
        scan=b[12+16*i:28+16*i]
        seq=[*b[44+4*i:48+4*i],tr[3]]
        assert tr[0]==0 and max(tr[1],tr[2],tr[4])<100 and tr[5]<400 and scan.max()<850
        assert np.all(np.diff(seq)>0) and tr[3]>8*scan.max()
        out[name]=dict(controls=dict(zip('Idle Mono Shallow Learn Light SingleBand'.split(),tr.tolist())),
                       threshold_scan=scan.tolist(),learning_1_2_4_8_16=list(map(float,seq)))
    return out

def proof(site):
    with np.load(D/'island.npz',allow_pickle=False) as tape:
        z=tape['pop'];s=tape['totals']
    assert z.shape[1:]==(128,80) and s.shape==(len(z),128,12) and 96<=len(z)<=128
    assert np.array_equal(start(site),z[0])
    for i in range(len(z)-1):assert np.array_equal(select(z[i],s[i,:,0],i,site),z[i+1])
    a=np.load(D/'assay.npz',allow_pickle=False)
    indices=np.argsort(-s[-1,:,0],kind='stable')[:8]
    assert np.array_equal(indices,a['ids'])
    idx=indices[a['runoff'].sum(1).argmax()]
    assert z[-1,idx].tobytes()==(D/'dev.bin').read_bytes()
    test=judge(a)
    assert test['passed'],test
    for name,seed in [('scales',1119100000),('solo',1119110000),('pvp',1119120000)]:
        assert np.all(a[name]['stamp']==seed+np.arange(512))
    return dict(site=site,generations=len(z),rows=128,worlds=16,index=int(idx),mean_runoff_R=float(a['runoff'].mean(1).max()),
                gen0_positive=int((s[0,:,0]>0).sum()),first_last_R=list(map(float,s[[0,-1],:,0].mean(1)/16)),
                first_last_shells=list(map(float,s[[0,-1],:,3].mean(1)/16)),**test)

def check(site):
    scan=audit()
    raw=json.loads((D/'unit.json').read_text())
    assert raw==json.loads((D/'sanitized.json').read_text())
    assert raw['leaked_bytes']==0 and raw['isolate_steps']==1536 and raw['exchange_hops']==2
    assert raw['dna_bytes']==80 and raw['flux'][-1]['snr']>3.8*raw['flux'][0]['snr']
    gates=dict(pilot=proof(site),ast=scan,unit=raw,latency=parse_latency((D/'latency.txt').read_text()))
    for mode in (3,4):
        data=np.load(D/f'scan{mode}.npz',allow_pickle=False)['rows']
        assert data.shape==(108544,15)
        gates[f'W{mode}']=reef(data)
    return gates

def verify():
    old=json.loads((OUT/'fixtures.json').read_text())
    assert check(old['pilot']['site'])==old
if __name__=='__main__':
    if len(sys.argv)>1:
        data=check(int(sys.argv[1]))
        dump(OUT/'fixtures.json',data,True)
    verify()
    print('PRE-FLIGHT PASS')

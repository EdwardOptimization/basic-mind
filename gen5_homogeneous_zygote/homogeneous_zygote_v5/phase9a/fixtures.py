"""Evidence for the pre-selection gates. Reads only the development packet."""
import json, hashlib, io
from pathlib import Path
import numpy as np
from pin import SRC,OUT,sha,dump
from evolve import POP,WORLDS,start,select
from design import bins,audit,load
from grades import grade

DEV=OUT/'development'
DEV_BASE=1218010000
def sonar(raw):
    b=np.frombuffer(raw,dtype='<i4').reshape(-1,15)
    assert b.shape==(512*(160+46),15)
    a=b[:81920]
    mat=b[len(a):].reshape(46,512,15)
    double=((a[:,3]>=2)&(a[:,0]>0)).sum()
    assert double==0 and a[:,0].mean()<20
    result=dict(births=len(a),blind_double_profit=int(double),blind_R=float(a[:,0].mean()),
                blind_gross_multiple=int((a[:,3]>=2).sum()),blind_max=int(a[:,0].max()),
                blind_earned=int((a[:,0]>0).sum()),blind_hard=int(a[:,3].sum()),
                blind_top_mean=float(a[:,0].reshape(160,512).mean(1).max()))
    for p,arena in enumerate(('solo','pvp')):
        d={}
        keys=('Idle','MonoRef','ShallowRef','CompliantLearnRef','LightRef','SingleBandRef','FullPushRef')
        for j,k in enumerate(keys):
            z=mat[7*p+j]
            d[k]=dict(R=float(z[:,0].mean()),alive=int(z[:,1].sum()),hard=int(z[:,3].sum()),
                      acid=int(z[:,4].sum()),broken=int(z[:,6].sum()))
        d['single_scan']=mat[14+16*p:30+16*p,:,0].mean(1).tolist()
        best=d['CompliantLearnRef']['R']
        assert best>25000 and d['Idle']['R']==0
        assert result['blind_R']<best/1000
        for k in ('MonoRef','LightRef','SingleBandRef'):assert d[k]['R']<best/20
        assert max(d['single_scan'])<best/10
        assert d['ShallowRef']['R']<best/3
        f=d['FullPushRef']
        assert f['R']<best/50 and f['broken']>19*f['hard'] and f['broken']>=512
        result[arena]=d
    return result

def get(p):return json.loads(p.read_text())

def pilot(p):
    meta=get(p/'run.json');site=meta['site']
    assert 100<=site<180
    z=np.load(p/'mature.npz',allow_pickle=False)
    pop,ledger=z['pop'],z['totals']
    n=len(pop);assert 96<=n<=128
    assert pop.shape==(n,POP,96) and ledger.shape==(n,POP,12)
    a=start(site)
    for g in range(n):
        np.testing.assert_array_equal(pop[g],a)
        t=ledger[g];assert np.all(t[:,0]>=0) and np.all(t[:,1]<=768*WORLDS)
        assert np.all(t[:,6]==WORLDS+t[:,4]-t[:,5])
        a=select(a,t[:,0],g,site)
    finalists=pop[-1,np.argsort(-ledger[-1,:,0],kind='stable')[:8]]
    labels=np.fromfile(p/'runoff.i64',dtype='<i8').reshape(8,128)
    ix=int(labels.sum(1).argmax());g=finalists[ix]
    assert (p/'candidate.bin').read_bytes()==g.tobytes()
    assert meta['sources']=={k:sha(SRC/k) for k in meta['sources']}
    plans=bins([g,g,g],DEV_BASE)
    raw=(p/'preview.i64').read_bytes()
    v=load(raw,plans)
    checks=audit(v,plans)
    rows,res,sw=grade(v,(p/'switch.csv').read_bytes())
    assert get(p/'graduation.json')==res and get(p/'socket.json')==sw and get(p/'tests.json')==rows
    assert sw['passed'] and res['science_conjunction'],res
    return dict(site=site,epochs=n,pop=POP,size=POP*WORLDS*n,
                finalist_means=labels.mean(1).tolist(),best=ix,
                g0=float(ledger[0,:,0].mean()/WORLDS),last=float(ledger[-1,:,0].mean()/WORLDS),
                hit=res,stimulus=sw['joint_hits'],checks=checks)

def outcomes(p):
    u=get(p/'unit.json')
    assert u['signed_gauges']==24 and u['isolate_steps']==1536 and not u['leaked_bytes'] and u['exchange_hops']==2
    assert u['dna_bytes']==96 and u['brittle_twins'] and u['delay_pairs']==9 and u['full_rank_max_outputs']==6
    assert (p/'sanitized.json').read_bytes()==(p/'unit.json').read_bytes()
    lat=np.loadtxt(p/'latency.txt',dtype='i8')
    assert lat.shape==(2,7) and lat[1,2]==256 and lat[1,1]>=6000 and lat[:,4].max()<1500000
    ast=get(p/'online.json')
    assert all(not k['violations'] for k in ast.values())
    probes={f'W{w}':sonar((p/f'sanity{w}.i32').read_bytes()) for w in (3,4)}
    parity=get(p/'parity.json')
    assert parity['delta']==0 and parity['count']>=64
    for sm in ('80','120'):
        log=(p/f'nvcc{sm}.log').read_text()
        assert f'sm_{sm}' in log and '0 bytes spill stores, 0 bytes spill loads' in log
    return dict(passed=True,probes=probes,unit=u,stress_p95_us=lat[1,4]/1000,
                spills=0,calibration=pilot(p),preflight_pool_digest=parity['pool_sha256'])

def verify():
    assert get(OUT/'fixtures.json')==outcomes(DEV)
    return True
if __name__=='__main__':verify()

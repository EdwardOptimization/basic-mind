#!/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python -B
"""Replay native lives, check artifact integrity and recompute decisions without analyze.py."""
import os,sys,subprocess,csv,math,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
if os.environ.get('E52_VERIFY')!='1':
    os.execvp('bash',['bash','-c','source cuda.sh; export E52_VERIFY=1; exec "$P" -B verify.py "$@"','verify',*sys.argv[1:]])
assert __debug__
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest
from audit_cal import calibration
from run import checks, evaluate, names, tests
R=Path('results')
def read(tag):
    with (R/(tag+'.csv')).open() as f:return list(csv.DictReader(f))
def same(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
def native(summary):
    sets=['zero','validation']+(['repeats'] if summary['decision']['repeat'] else [])
    arms=names+(['2B-repeat1','2B-repeat2'] if len(sets)==3 else [])
    data=defaultdict(dict);tim={};raw=defaultdict(list)
    for tag in sets:
        for r in read(tag):
            key=(r['arm'],r['test'],int(r['seed']))
            ident=(r['branch'],int(r['start']))
            assert ident not in data[key]
            assert (tag=='zero')==(key[0]=='2B-ZeroShot')
            raw[key].append(','.join(r.values()))
            data[key][ident]={k:float(v) for k,v in r.items() if k not in ('test','arm','branch')}
        for row in read(tag+'_timing'):
            key=(row['arm'],row['test'],int(row['seed']))
            assert key not in tim
            tim[key]=row
    assert len(data)==len(tim)==len(arms)*96
    table={(g['arm'],g['test']):g for g in summary['groups']}
    curves={(g['arm'],g['test'],g['t']):g for g in summary['curves']}
    lives={(g['arm'],g['test'],int(g['seed'])):g for g in read('per_seed')}
    assert lives.keys()==data.keys()==tim.keys()
    assert len(table)==4*len(arms) and len(curves)==10*len(arms)
    scores={};stable={};checks=0;replayed=0;clones=0;prefix=[]
    for arm in arms:
        safe_all=[];upr_safe=[]
        for k,test in enumerate(tests):
            g=table[arm,test]
            times=[30,60,90,150,210] if k<2 else [210]
            hits=[];T=[];P=[];Z=[];healthy=[];lat=[];rep=[];ur=[];falls=0;active0=0;storm=0;low=1;alltim=[]
            for i in range(24):
                key=(arm,test,3201+i);res=data[key];l=lives[key]
                if i==0:
                    src='raw/'+arm+'.npz' if arm not in names else None
                    rows,_=evaluate(arm,k,3201,1,src)
                    assert rows==raw[key],key
                    replayed+=1
                mask=[10,160,0,[10,2,40,32,10,8,40,32][i%8]][k]
                assert len(res)==12+len(times)
                for (b,start),r in res.items():
                    assert all(math.isfinite(v) for v in r.values())
                    broken=start>=60 and (start<300 or k==3)
                    assert r['mask']==(mask if broken else 0)
                    assert r['gain']==(2 if k==2 else 0)
                    assert r['torque']==r['silent']==0 and r['clock']<1e-6
                    assert r['checks']==6000*int(r['mask']).bit_count()
                    checks+=int(r['checks'])
                    if b!='live':
                        clones+=1
                        assert r['writes']==0
                        if b=='Z':assert r['w_l1']==0
                        else:assert r['w_l1']==res['live',start]['w_l1']
                    if arm in names[-2:]:assert r['w_l1']==r['writes']==0
                live=[res['live',j] for j in range(0,330,30)]
                h,s=live[:2];healthy.append(h['sum_v']*2/3)
                low=min(low,h['low'],s['low'])
                active0+=h['active'];storm+=s['active']
                if not h['active']+s['active']:assert h['diff']==s['diff']==h['writes']==s['writes']==0
                if h['low']<=0 or s['low']<=0:
                    first=lambda name:next((int(p[name]+j*30000) for j,p in enumerate(live[:2]) if p[name]>=0),None)
                    prefix.append(dict(arm=arm,test=test,seed=3201+i,fall_ms=first('fall_ms'),gate_ms=first('first_ms')))
                ok=min(r['low'] for r in live)>0;falls+=int(not ok)
                good=[];v=[]
                for t in times:
                    p=res['P',t+60];v.append(p['sum_v']*2/3)
                    good.append(int(ok and p['low']>0 and v[-1]>=40 and p['caps']>0))
                hits.append(good);P.append(v);Z.append(res['Z',270]['sum_v']*2/3)
                same(l['P_ok'],good[-1]);same(l['P'],v[-1]);same(l['PZ'],v[-1]-Z[-1])
                if arm in names[-2:]:assert v[-1]==Z[-1]
                if k<2:
                    z=next((times[j] for j in range(4) if good[j]+good[j+1]==2),240)
                    T.append(z);same(l['T'],z)
                if k<3:
                    delay=live[10]['last_ms'];rep.append(delay)
                    if ok:ur.append(delay)
                tm=tim[key]
                assert int(tm['n'])==(13500 if k==3 else 12000)
                assert int(tm['n_active'])==sum(r['active'] for r in live[2:11 if k==3 else 10])
                lat.append(float(tm['active_p99_ms']));alltim.append(float(tm['all_p99_ms']))
                assert (lat[-1]>0)==(int(tm['n_active'])>0)
            H=np.array(hits);V=np.array(P)
            scores[arm,test]=H[:,-1]
            common=np.mean(healthy)>=450 and low>0 and active0==storm==0 and max(lat)<.2
            safe_all.append(bool(common and max(rep,default=0)<=200))
            upr_safe.append(bool(common and max(ur,default=0)<=200))
            assert g['safe']==safe_all[-1] and g['safe_upright']==upr_safe[-1]
            for key,v in dict(success=H[:,-1].sum(),P=V[:,-1].mean(),Z=np.mean(Z),PZ=np.mean(V[:,-1]-Z),
                              falls=falls,healthy=np.mean(healthy),p99=max(lat),all99=max(alltim),
                              prefix_low=low,awake=active0,storm=storm).items():same(g[key],v)
            if k<3:
                same(g['delay_max'],max(rep));same(g['delay_late'],sum(d>200 for d in rep))
                same(g['upr_late'],sum(d>200 for d in ur))
                if ur:same(g['upr_max'],max(ur))
            if k<2:
                stable[arm,test]=(np.array(T)<=150).astype(int)
                same(g['stable'],sum(stable[arm,test]))
                for j,t in enumerate(times):
                    q=curves[arm,test,t];same(q['hits'],H[:,j].sum());same(q['speed'],V[:,j].mean())
                    same(q['cum'],sum(tt<=t for tt in T));same(q['first'],T.count(t))
        gates=summary['gates'][arm]
        assert gates['safety']==all(safe_all) and gates['safety_upright']==all(upr_safe)
        assert gates['four']==all(scores[arm,z].sum()>=15 and table[arm,z]['PZ']>0 for z in tests)
        assert gates['efficiency']==all(stable[arm,z].sum()>=15 for z in tests[:2])
        print('native replay + recomputation',arm,flush=True)
    a,b=names[1:3];dec=summary['decision']
    delta=sum(scores[a,z]-scores[b,z] for z in tests)
    assert delta.tolist()==dec['primary']['seed_deltas']
    # Independently enumerate signed sums by convolution over absolute seed differences.
    dist=np.ones(1)
    for m in abs(delta):
        if m:
            kernel=np.zeros(2*m+1);kernel[0]=kernel[-1]=.5
            dist=np.convolve(dist,kernel)
    prob=dist[len(dist)//2+delta.sum():].sum()
    same(dec['primary']['p'],prob)
    tests3=[]
    for r in dec['targets']:
        x=stable if r['metric']=='stable' else scores
        d=x[a,r['test']]-x['E3',r['test']]
        p=binomtest(int(sum(d>0)),int(sum(d!=0)),alternative='greater').pvalue if d.any() else 1.
        same(p,r['p']);same(r['mean'],d.mean())
        tests3.append((p,r['holm'],d.sum()))
    assert len(tests3)==3
    adj=0
    for j,(p,val,net) in enumerate(sorted(tests3)):
        adj=max(adj,min(1,p*(3-j)));same(val,adj)
    assert dec['beats_random']==(prob<.05)
    assert dec['beats_E3']==(min(x[1] for x in tests3)<.05)
    assert dec['repeat']==bool(prob<.05 and delta.sum()>=10 and max(x[2] for x in tests3)>0)
    assert dec['breakthrough']==bool(dec['beats_random'] and dec['beats_E3'] and summary['gates'][a]['safety'])
    return dict(validation_lives=len(data),replayed_lives=replayed,replay_seed=3201,clones=clones,
                validation_torque_checks=checks,bad_channel_max=0.,primary_p=prob,early_falls=prefix,statistics='PASS')
def verify():
    write=sys.argv[1:]==['--record']
    assert write or len(sys.argv)==1
    if not write:checks('checksums')
    checks('initial','world','inputs','meta','deploy','qualified','zero','frozen')
    summary=json.loads((R/'summary.json').read_text())
    assert summary['payload_bytes']==2648
    train=read('bptt')
    assert len(train)==1200 and all(int(r['step'])==i+1 and int(r['n'])==(8,6)[i%2] for i,r in enumerate(train))
    assert all(math.isfinite(float(x)) for r in train for x in r.values())
    assert all(sum(float(r[k]) for r in train)>0 for k in ['cell_grad','head_grad'])
    assert len(read('world_fit'))==240
    assert len(read('bench_timing'))==8 and all(float(r['active_p99_ms'])<.2 for r in read('bench_timing'))
    assert all(float(r['torque'])==0 for r in read('bench'))
    assert set(summary['unit'])>={'MetaEvoDNA-2B','Random-2B','2B-Calibrated','Random-2B-Calibrated'}
    subprocess.run([os.environ['G'],'-B','audit_gpu.py'],check=True)
    result=json.loads(Path('tmp/gpu.json').read_text())
    models=list(summary["unit"])
    subprocess.run([os.environ["G"],"-B","sequence.py","tmp/sequence.csv",*models],check=True,env=dict(os.environ,OMP_WAIT_POLICY="PASSIVE"))
    assert Path("tmp/sequence.csv").read_bytes()==(R/"sequence.csv").read_bytes()
    seq=read("sequence")
    assert len(seq)==len(models)*192
    result["sequence_peak"]=max(float(q[k]) for q in seq for k in ["action","head_stats","synapse","ou","elig"])
    assert result["sequence_peak"]<1e-5
    result['calibration']=calibration()
    if summary['decision']['repeat']:
        checks('frozen1','frozen2')
        result['repeats']=[calibration(i) for i in (1,2)]
    result.update(native(summary))
    result.update(integrity='PASS',scientific_breakthrough=summary['decision']['breakthrough'],
                  runtime='MuJoCo 4.2.0 FP64 / float32 control / OpenMP 28',prelocked_hashes='PASS')
    dest=R/'audit.json'
    if write:dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    else:
        assert result==json.loads(dest.read_text())
        checks('checksums')
    size=sum(p.stat().st_size for p in Path('.').rglob('*') if p.is_file())
    assert size<150_000_000
    print('integrity PASS',size,'bytes. Scientific breakthrough',result['scientific_breakthrough'])
if __name__=='__main__':verify()

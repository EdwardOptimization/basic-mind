"""Fail closed. Summarize only the healthy selection replay and engineering fixtures."""
import runtime
from pathlib import Path
import json,csv
import numpy as np
from dynamics import spectrum
import pipeline as p

def diagnostics(rec,scores,winners,gate):
    rows={k:[] for k in ['atp_xray','sparse_td_xray','w_dq_xray','gate_detail']}
    result=dict(status='STOP_CHAMPION_GATE_FAILED',scope='healthy_selection_only',blind_lives=0,
                clones=0,paired_tests=0,transfer_winner=None,failures=gate['failures'],healthy={})
    windows={'birth':(0,20),'storm_time_no_storm':(20,40),'pre':(50,60),'wake_time_no_injury':(60,70),
             'adapt_time_healthy':(70,300),'early_adapt_time_healthy':(70,150),
             'late_adapt_time_healthy':(220,300),'repair_time_no_repair':(300,330),'full':(0,330)}
    for a,name in enumerate("ABCD"):
        c=winners[a]
        r=rec[a,c]
        b=2*np.tanh(.5*p.loadgenes()[a].astype('d'))
        g=lambda u:.5+.5*np.tanh(u)
        base=dict(scope='healthy_selection_only',arm=name,hz=50 if a<2 else 5,candidate=c)
        s=scores[a,c]
        z=result['healthy'][name]=dict(**base,U=s[...,0].mean(),K=s[...,1].mean(),ATP_total=s[...,4].mean(),
             K_per_ATP=(s[...,1]/s[...,4]).mean(),wake_ratio=r[:,:,60:70,7].mean()/r[:,:,50:60,7].mean(),
             late_early_remodel=r[:,:,220:300,22].mean()/r[:,:,70:150,22].mean())
        td=dict(**base,trace=.48+.51*g(.64+b[34]),lr=.002+.148*g(b[68]),gamma=.96*g(b[69]),
                norm_V=r[...,23].mean(),abs_V=r[...,48].mean(),abs_td=r[...,20].mean(),abs_mod=r[...,50].mean(),
                blind_td_share=r[...,49].sum()/r[...,20].sum(),blind_mod_share=r[...,51].sum()/r[...,50].sum(),
                retention='unmeasured')
        z.update(td)
        rows['sparse_td_xray'].append(td)
        for w,(l,h) in windows.items():
            v=r[:,:,l:h].mean((0,1,2))
            x=dict(**base,window=w,start=l,end=h,ATP_total=v[19],ATP_active=v[19]-.70,atp_col=v[21],
                   atp_remodel=v[22],atp_dither=v[24],remodel_x40=40*v[22],dither_x12=12*v[24],
                   sum_p2=v[8],p_max=v[9],sigma=v[43],sigma2=v[7],action2=v[52],SNR=v[52]/v[7],
                   wake_ratio=z['wake_ratio'],late_early_remodel=z['late_early_remodel'])
            if w=='full':z.update(x)
            if l==220:z['late_remodel']=v[22]
            rows['atp_xray'].append(x)
            for f,n in enumerate([8,8,8,6]):
                u=r[:,f,l:h,29:29+n]
                rows['w_dq_xray'].append(dict(**base,window=w,slot=f,body='Quad8' if n==8 else 'Crawler6',
                   cohort='live_only',mean=u.mean(),mean_abs=abs(u).mean(),rms=np.sqrt((u*u).mean()),end_abs=abs(u[:,-1]).mean()))
        for stage in ['pre','champion']:
            t=json.loads(Path('raw/'+stage+'.json').read_text())['arms'][name]
            for case,values in t['parity'].items():
                n,hz=map(int,case.split('_'))
                rows['gate_detail'].append(dict(stage=stage,arm=name,n=n,hz=hz,**values,
                     joint_max_all_cases=t['perm_error'],imu_max_all_cases=t['imu_error']))
    return result,rows

def write_or_check(name,data):
    if Path(name).exists():assert json.loads(Path(name).read_text())==data,name
    else:p.dump(name,data)

def stopped(verify):
    p.check('initial','sources','training','native','frozen','champion.failed')
    assert all(not Path(name).exists() for name in ['champion.sha256','stage2.sha256','raw/hex12.xml','raw/blind.npz','raw/blind.json'])
    src=Path('../s15r8_purehebb_nobetafloor')
    assert Path('reference.hpp').read_bytes()==(src/'brain.hpp').read_bytes()
    for name in ['world.hpp','streams.py','warm.py','atlas.py','raw/quad.xml','raw/crawler.xml']:
        assert Path(name).read_bytes()==(src/name).read_bytes()
    assert Path("train.py").read_text().split("def sentinel")[0]==(src/"train.py").read_text().split("def main()")[0]
    result=dict(engineering='FAIL',training=verify.history(),blind=dict(lives=0,clones=0,Hex12='sealed'),statistics='not run')
    assert result['training']['lives']==1228800
    result['training']['gpu_sentinel_checks']=196608
    units=[]
    for champ,key in [(False,'pre'),(True,'champion')]:
        old=verify.read('raw/'+key+'.json')
        new=verify.gates(champ)
        assert {k:v for k,v in old.items() if k!='utc'}=={k:v for k,v in new.items() if k!='utc'}
        assert old['passed']==(not champ)
        result[key]=dict(passed=old['passed'],reproduced=True,failures=old['failures'],utc=old['utc'])
        for a,v in old['arms'].items():
            assert v['blind_ticks']==690 and len(v['parity'])==6 and len(v['scaling'])==30
            for x in v['scaling']:units.append([key,a,*[str(t) for t in x.values()]])
        print(key,'reproduced',old['failures'],flush=True)
    assert units==[list(r.values()) for r in verify.rows('unit_scaling')]
    old=verify.read('raw/selection.json')
    train=verify.read('raw/timing.json')
    assert result['pre']['utc']<train['start']<train['finish']<old['start']<old['finish']<Path('LOCK.md').read_text().strip().splitlines()[-1]<result['champion']['utc']
    lib=p.compile_native('independent')
    scores,rec,P,replay=p.run(lib,False,p.panel())
    for k in ('sha','n','trajectories','checks'):assert old[k]==replay[k],k
    assert old['n']==1024 and max(verify.peak(old),verify.peak(replay))<.2
    assert np.array_equal(scores,np.load('raw/selection.npz')['scores'])
    assert np.array_equal(scores[:,:,:,:3],np.repeat(scores[:,:,:,:1],3,axis=3))
    verify.observer(rec,scores)
    winners=verify.validate(scores)
    result['selection']=dict(lives=1024,winners=winners,replay_identical=True,sha=old['sha'],trajectories=old['trajectories'],
                      p99_ms=verify.peak(old),replay_p99_ms=verify.peak(replay))
    result['raw_bytes']=sum(x.stat().st_size for x in Path('raw').iterdir())
    assert result['raw_bytes']<30000000
    summary,tab=diagnostics(rec,scores,winners,result['champion'])
    for k,rows in tab.items():
        target='results/'+k+'.csv'
        if Path(target).exists():
            assert verify.rows(k)==[{k:str(v) for k,v in row.items()} for row in rows]
        else:
            with open(target,'x') as f:
                wr=csv.DictWriter(f,fieldnames=rows[0])
                wr.writeheader()
                wr.writerows(rows)
    write_or_check('results/summary.json',summary)
    write_or_check('results/micro_rnn_spectrum.json',spectrum())
    if Path('results/audit.json').exists():
        result['selection']['replay_p99_ms']=verify.read('results/audit.json')['selection']['replay_p99_ms']
        assert result['selection']['replay_p99_ms']<.2
    write_or_check('results/audit.json',result)
    print('PGPE and all 1024 native healthy lives reproduced. FAIL champion parity. Hex12 sealed.',flush=True)
    raise SystemExit(2)

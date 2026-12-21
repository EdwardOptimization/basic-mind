"""Reconstruct the tables with stdlib statistics, independently of analyze.py."""
from pathlib import Path
import csv,json,hashlib,math,statistics as st,subprocess,sys,os
from collections import defaultdict
from itertools import combinations
os.chdir(Path(__file__).resolve().parent)
os.environ.update(OMP_NUM_THREADS='28',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1')
sys.dont_write_bytecode=True
import run
assert __debug__
R=Path('results')
A=['E3','E1c','Explore-Frozen','Frozen-Base']
S=['aba','front','rear','gain','crawler']
seeds=range(3101,3133)
def read(name):
    with (R/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def check(actual,expected):
    if isinstance(expected,dict):
        assert {k for k in actual if actual[k]!=''}==set(expected),(actual,expected)
        for k,v in expected.items():check(actual[k],v)
    elif isinstance(expected,(str,bool)):
        assert str(actual)==str(expected),(actual,expected)
    else:
        assert math.isclose(float(actual),expected,rel_tol=1e-11,abs_tol=1e-10),(actual,expected)
def index(rows,*keys):
    x={tuple(str(r[k]) for k in keys):r for r in rows}
    assert len(x)==len(rows)
    return x
def value(x):
    return {k:(v if k in ['arm','test','branch'] else float(v)) for k,v in x.items()}
def speed(q):return q['sum_v']*1000/1500
def ok(q,low):return int(low>0 and q['low']>0 and q['sum_v']>=60 and q['caps']>=1)
def validate_files():
    for p in ('locked.sha256','inputs.sha256','engine.sha256'):
        subprocess.run(['sha256sum','--quiet','-c',p],check=True)
    pre=Path('LOCK.md').read_bytes().split(b'\n## '+ '校准后'.encode())[0]
    assert hashlib.sha256(pre).hexdigest()==Path('initial.sha256').read_text().split()[0]
    assert run.sha('../e3_scale500k_multimorph/core.hpp')==run.sha('../e1c_warp_aligned/core.hpp')
    assert Path('inputs.sha256').read_text().splitlines()[:8]==Path('../e4_0_causal_fork_and_rank_audit/inputs.sha256').read_text().splitlines()[:8]
    assert Path('selected').read_text().strip()=='2'
    assert run.genes()[0].astype('f').nbytes==208
def calibrate():
    raw=[value(q) for q in read('calibration')]
    assert len(raw)==312 and {q['arm'] for q in raw}=={'Frozen-Base'}
    ans=[]
    for n in [1,2,3]:
        a=[r for r in raw if r['gain']==n and r['branch']=='live']
        assert len(a)==88 and {r['seed'] for r in a}==set(range(3001,3009))
        h=st.mean(speed(q) for q in a if q['start']==0)
        v=st.mean(speed(q) for q in a if 60<=q['start']<300)
        fall=len({r['seed'] for r in a if r['low']<=0})
        ans.append(dict(candidate=n,healthy=h,damaged=v,falls=fall,drop=1-v/h,eligible=fall<=2 and v<=h/2 and 30<=v<=200))
    assert [r['candidate'] for r in ans if r['eligible']]==[2]
    return ans
def replay():
    for s in S:
        raw=read(s)
        expect=[','.join(r.values()) for r in raw if r['seed']=='3101']
        for nf in (False,True):
            got,_=run.batch(s,2 if s=='gain' else 0,1,nofork=nf,tmp='.replay')
            assert got==[r for r in expect if not nf or r.split(',')[6]=='live'],(s,nf)
def distribution():
    counts=defaultdict(int);masks=defaultdict(list);faults=defaultdict(list);repairs=defaultdict(list);gain=defaultdict(list)
    for s in S:
        rr=defaultdict(dict)
        for row in read(s):
            q=value(row);rr[q['arm'],int(q['seed'])][int(q['start']),q['branch']]=q
        for (a,i),r in rr.items():
            live=[q for (t,k),q in r.items() if k=='live']
            low=min(q['low'] for q in live)
            if low>0:
                for j,t in enumerate([240,450] if s=='aba' else [] if s=='crawler' else [300],1):
                    repairs[a,s,str(j)].append(r[t,'live'])
            if s=='aba':continue
            p=r[270,'P'];y=ok(p,low);counts[a,str(i)]+=y
            faults[a,s].append((min(low,p['low'])<=0,min(low,p['low'])>0 and speed(p)<40,y,ok(r[270,'Z'],low)))
            if s=='crawler':masks[a,str(int(p['mask']))].append((y,low<=0))
            if s=='gain':gain[a].extend(speed(q) for q in live if 60<=q['start']<300)
    for name,keys,source in [('joint',['arm','seed'],counts),('returns',['arm','test','repair'],repairs),
            ('failure_modes',['arm','test'],faults),('crawler_masks',['arm','mask'],masks),('gain_full',['arm'],{(a,):v for a,v in gain.items()})]:
        tab=index(read(name),*keys)
        for key,v in source.items():
            a=dict(zip(keys,key))
            if name=='joint':a.update(count=v)
            if name=='returns':a.update(n=len(v),action_diff=sum(q['diff'] for q in v),over200=sum(q['last_ms']>200 for q in v))
            if name=='gain_full':a.update(damaged=st.mean(v))
            if name=='crawler_masks':
                u,w=zip(*v);a.update(n=len(v),success=sum(u),falls=sum(w))
            if name=='failure_modes':
                f,l,y,z=map(sum,zip(*v));a.update(fall=f,slow=l,no_cap=32-f-l-y,ok=y,zero_ok=z)
            check(tab.pop(key),a)
        assert not tab

def verify():
    validate_files()
    ca=calibrate()
    summary=json.loads((R/'summary.json').read_text())
    assert set(summary)=={'groups','curves','paired','gates'}
    life=index(read('per_seed'),'test','arm','seed')
    probes=index(read('probes'),'test','arm','seed','point','branch')
    tab={k:[index(d,*keys) for d in [read(k),summary[k]]] for k,keys in
         [('groups',['test','arm']),('curves',['test','arm','seconds']),('paired',['test','arm','contrast'])]}
    def match(name,k,val):
        for t in tab[name]: check(t.pop(k),val)
    data=defaultdict(list);groups={};total=0;blocks=0;maxerr=0.;ret=[];unsafe=[]
    for test in S:
        raw=defaultdict(dict)
        for x in read(test):
            q=value(x)
            assert q['gain']==(2 if test=='gain' else 0)
            assert all(math.isfinite(v) for v in q.values() if isinstance(v,float))
            assert q['clock']<1e-6 and q['torque']==q['silent']==0
            assert q['sublow']<=q['low'] and q['checks']==int(q['mask']).bit_count()*6000
            assert q['writes']==(q['active'] if q['branch']=='live' and q['arm'] in A[:2] else 0)
            if q['branch']=='Z' or q['arm'] in A[2:]:assert q['w_l1']==0
            if q['start']<60:assert q['active']==q['writes']==q['diff']==q['w_l1']==0 and q['low']>0
            total+=int(q['checks']);blocks+=1;maxerr=max(maxerr,q['clock'])
            z=raw[q['arm'],q['seed']];k=(q['start'],q['branch'])
            assert k not in z
            z[k]=q
        timing=index(read(test+'_timing'),'arm','seed')
        assert len(raw)==len(timing)==128
        for a in A:
            timeline=defaultdict(list)
            for seed in seeds:
                kk=(test,a,str(seed));key=dict(test=test,arm=a,seed=seed)
                rr=raw[a,seed]
                aba=test=='aba'
                starts=list(range(0,510 if aba else 330,30))
                slots={240:['P','Z'],450:['P'],480:['P','Z','old']} if aba else {270:['P','Z']}
                if test in ('front','rear'):slots.update({t:['P'] for t in [90,120,150,210]})
                assert set(rr)=={(i,'live') for i in starts}|{(t,b) for t in slots for b in slots[t]}
                l={i:rr[i,'live'] for i in starts}
                damage=[]
                for (t,b),q in rr.items():
                    if aba:
                        m=10 if 60<=t<240 or t==480 else 160 if 270<=t<450 else 0
                        if b!='live':m=160 if t==450 else 10
                    else:
                        m={'front':10,'rear':160,'gain':0,'crawler':[10,2,40,32,10,8,40,32][(seed-3101)%8]}[test]
                        if t<60 or (t==300 and test!='crawler'):m=0
                    assert q['mask']==m
                    if b=='live' and (m or (test=='gain' and 60<=t<300)):damage.append(t)
                tm=value(timing[a,str(seed)])
                assert tm['n']==len(damage)*1500 and tm['n_active']==sum(l[t]['active'] for t in damage)
                assert tm['all_p99_ms']>0 and (tm['active_p99_ms']>0)==(tm['n_active']>0)
                low=min(q['low'] for q in l.values())
                v=dict(**key,healthy=speed(l[0]),low=low,fall=int(low<=0),sublow=min(q['sublow'] for q in l.values()),
                       prefix_low=min(l[0]['low'],l[30]['low']),prefix_active=0,prefix_writes=0,prefix_diff=0,
                       silent=0,torque=0,p99=tm['active_p99_ms'],all99=tm['all_p99_ms'],active=tm['n_active'],mask=l[60]['mask'])
                for i,t in enumerate(([240,450] if aba else [] if test=='crawler' else [300]),1):
                    for k in ['last_ms','writes','silent','diff']:v[f'repair{i}_{k}']=l[t][k]
                    if low>0 and l[t]['last_ms']>200:ret.append([test,a,seed,i,int(l[t]['last_ms']),int(l[t]['active'])])
                passed=[]
                for t in sorted(slots):
                    p=rr[t,'P'];pre=min(l[j]['low'] for j in l if j<t)
                    point={240:'A1',450:'B',480:'A2'}[t] if aba else str(t-60)
                    for b in slots[t]:
                        q=rr[t,b]
                        if a in A[2:]:assert all(q[k]==p[k] for k in q if k!='branch')
                        check(probes.pop(kk+(point,b)),dict(**key,point=point,branch=b,speed=speed(q),captures=q['caps'],
                              active=q['active'],floor=min(low,q['low']),success=ok(q,low),prefix_success=ok(q,pre)))
                        if aba:
                            tag=point+'_'+{'P':'pure','Z':'zero','old':'old'}[b]
                            v[tag]=speed(q);v[tag+'_success']=ok(q,low)
                    if not aba:
                        timeline[t-60].append((speed(p),ok(p,low),ok(p,pre)))
                        passed.append(str(ok(p,low)))
                if aba:
                    assert rr[480,'old']['w_l1']==rr[240,'P']['w_l1']
                    v.update(A1_first30s=speed(l[60]),A2_relearn_30s=speed(l[480]),A2_zero_shot_pure=v['A2_pure'])
                else:
                    p=rr[270,'P'];z=rr[270,'Z']
                    v.update(pre=speed(l[240]),pure=speed(p),caps=p['caps'],success=ok(p,low),floor=min(low,p['low']),
                             probe_fall=int(p['low']<=0),gate=p['active']/1500,zero=speed(z),PZ=speed(p)-speed(z))
                    if len(slots)==5:v['T']=[30,60,90,150,240][''.join(passed).find('11')]
                check(life.pop(kk),v)
                data[test,a].append(v)
            rows=data[test,a]
            def series(k):return [r[k] for r in rows]
            def avg(k):return st.mean(series(k))
            g=dict(test=test,arm=a,n=32,healthy=avg('healthy'),prefix_low=min(series('prefix_low')),prefix_active=0,prefix_writes=0,prefix_diff=0,
                   falls=sum(series('fall')),low=min(series('low')),sublow=min(series('sublow')),p99=max(series('p99')),all99=max(series('all99')),silent=0,torque=0)
            gate=g['p99']<.2 and g['healthy']>=450
            for i in [1,2]:
                prefix=f'repair{i}_'
                if prefix+'last_ms' not in rows[0]:continue
                good=[r[prefix+'last_ms'] for r in rows if not r['fall']]
                g.update({prefix+'max':max(good),prefix+'median':st.median(good),prefix+'allmax':max(series(prefix+'last_ms')),
                          prefix+'diff':sum(series(prefix+'diff')),prefix+'writes':sum(series(prefix+'writes'))})
                gate=gate and max(good)<=200
            g['safe']=gate
            if not gate:unsafe.append([test,a])
            if aba:
                for k in ['A1_pure','A1_zero','B_pure','A2_pure','A2_zero','A2_old']:
                    g[k]=avg(k);g[k+'_n']=sum(series(k+'_success'))
                for k in ['A1_first30s','A2_relearn_30s']:g[k]=avg(k)
                g['both']=sum(r['A1_pure_success'] and r['A2_pure_success'] for r in rows)
                for k in ['A2_pure-A1_pure','A2_pure-A2_zero','A2_relearn_30s-A1_first30s','A1_pure-A1_zero','A2_pure-A2_old']:
                    u,v=k.split('-');g[k]=avg(u)-avg(v)
                    paired(match,test,a,k,[r[u]-r[v] for r in rows])
            else:
                for k in ['pre','pure','zero','PZ','caps','gate']:g[k]=avg(k)
                q1,med,q3=st.quantiles(series('pure'),method='inclusive')
                g.update(median=med,q25=q1,q75=q3,success=sum(series('success')),floor=min(series('floor')),probe_falls=sum(series('probe_fall')))
                paired(match,test,a,'P-Z',series('PZ'))
                if len(timeline)==5:
                    g.update(T_median=st.median(series('T')),stable=32-series('T').count(240),stable_final=sum(r['T']<240 and r['success'] for r in rows))
                    for t,z in timeline.items():
                        x,y,w=zip(*z)
                        match('curves',(test,a,str(t)),dict(test=test,arm=a,seconds=t,speed=st.mean(x),success=sum(y),prefix_success=sum(w),T_count=series('T').count(t)))
            groups[test,a]=g
            match('groups',(test,a),g)
        for u,v in combinations(A,2):
            for k in (['A1_pure','B_pure','A2_pure'] if aba else ['pure','pre','success','PZ']+(['T'] if test in ('front','rear') else [])):
                paired(match,test,u+' vs '+v,k,[x[k]-y[k] for x,y in zip(data[test,u],data[test,v])])
    assert not life and not probes and not any(t for tables in tab.values() for t in tables)
    for a in A[:2]:
        m,f,b,g,c=[groups[s,a] for s in S]
        safe=all(groups[s,a]['safe'] for s in S)
        check(summary['gates'][a],dict(memory=all(m[x+'_n']>=20 for x in ['A1_pure','B_pure','A2_pure']) and
              m['A2_pure']>=m['A1_pure'] and m['A2_pure']>m['A2_zero'] and m['A2_relearn_30s']>=m['A1_first30s'],
              gain=g['success']>=20 and g['pure']>max(g['zero'],groups['gain',A[-1]]['pure']),
              efficiency=f['stable']>=20 and b['stable']>=20,
              reliability=safe and all(z['success']>=20 and z['pure']>z['zero'] for z in [f,b,g,c]),hard_safety=safe))
    distribution()
    replay()
    return dict(integrity='PASS',scientific=summary['gates'],calibration=ca,mothers=640,probes=blocks-128*(17+4*11),
                blocks=blocks,broken_torque_checks=total,max_broken_torque=0,max_clock_error=maxerr,
                prefix_writes=0,prefix_active=0,prefix_action_diff=0,silent_diff=0,unsafe_groups=unsafe,
                repair_violations_test_arm_seed_repair_ms_active_ticks=ret,representative_seed=3101,
                exact_native_replays=20,exact_no_probe_replays=20,independent_reduction='all groups, per_seed, probes, paired, curves, gates',
                timing='per-life measured p99 inputs; replay excludes wall clock')
def paired(match,test,a,k,d):
    m=st.mean(d);sd=st.stdev(d);h=2.04*sd/math.sqrt(32)
    match('paired',(test,a,k),dict(test=test,arm=a,contrast=k,mean=m,sd=sd,lo=m-h,hi=m+h,pos=sum(x>0 for x in d),tie=d.count(0),neg=sum(x<0 for x in d)))
if __name__=='__main__':
    out=verify()
    audit=R/'audit.json'
    if '--init' in sys.argv:
        assert not audit.exists()
        audit.write_text(json.dumps(out,indent=2)+'\n')
    else:
        assert json.loads(audit.read_text())==out
        subprocess.run(['sha256sum','--quiet','-c','checksums.sha256'],check=True)
    print('PASS',out['mothers'],out['probes'],out['broken_torque_checks'],out['scientific'])

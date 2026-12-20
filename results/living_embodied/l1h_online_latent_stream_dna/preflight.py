from audit_core import *
def precheck():
 dna=locked()
 assert dna.dtype==np.float32 and dna.shape==(26,) and P('raw/stream_dna.npz').stat().st_size<1024
 source=source_check()
 dev=np.load('raw/dev.npy',mmap_mode='r')
 raw=stream_check(dna,dev)
 rows=readcsv('dev_summary')
 assert len(rows)==16
 for i,d in enumerate(rows):
  assert (int(d['seed']),d['arm'])==(101+i//4,names[i%4])
  check_row(dev[i],d)
  assert float(d['torque'])==float(d['probe_errors'])==0
 train,ret,val=map(readcsv,['training','retest','validation'])
 for group,ss,n in [(train,range(1,13),2800),(ret,range(1,13),660),(val,range(13,17),784),(readcsv('modes'),range(1,13),144)]:
  assert len(group)==n and set(values(group,'seed'))==set(ss)
  assert not values(group,'probe_errors').any() and not values(group,'torque').any()
 assert {r['bad'] for r in train}=={'1','3','5','7','1-3','1-7','3-5'}
 bank=json.loads(P('raw/selection.json').read_text())
 scores={}
 for candidate in bank['scores']:
  group=[d for d in ret if d['candidate']==candidate]
  assert len(group)==len(set((x['seed'],x['stream']) for x in group))==60
  objective=.65*values(group,'pure_v')+.25*values(group,'late_v')+.10*values(group,'injury_v')-85*values(group,'fall')
  scores[candidate]=objective.mean()-.5*objective.reshape(5,12).mean(0).std()/np.sqrt(12)
  assert abs(scores[candidate]-bank['scores'][candidate])<1e-10
 assert max(scores,key=scores.get)==bank['candidate']=='center6'
 assert np.array_equal(np.load('raw/generations.npz')['centers'][6],dna)
 assert np.array_equal(np.load('raw/paired_prior.npy'),np.stack([randomdna(s) for s in range(101,105)]))
 curve=readcsv('evolution')
 assert len(curve)==30
 for i,d in enumerate(curve):
  vs=[v for v in val if int(v['gen'])==i]
  assert len(vs)==int(d['n'])==(320 if i==0 else 16)
  assert abs(values(vs,'pure_v').mean()-float(d['pure_v']))<1e-10
 assert np.max(json.loads(P('results/replay.json').read_text()))<1e-9
 a=rows[::4];v=lambda k:float(values(a,k).mean())
 gain=float(curve[-1]['pure_v'])-float(curve[0]['pure_v'])
 one=dict(health=v('health_v'),upright=v('upright'),updates=v('updates'),mismatch=v('mismatch'),storm_wake=v('storm_wake'),switch=max(float(d['switch_ms']) for d in a if not float(d['fall'])),p99=max(values(a,'p99_ms')),silent_mismatch=v('silent_mismatch'),explained=v('explained'))
 two=dict(validation=gain,late=v('late_v'),pure=v('pure_v'),over_frozen=v('late_v')-values(rows[1::4],'late_v').mean(),over_random=v('late_v')-values(rows[2::4],'late_v').mean(),climb=v('late_v')-v('early'))
 ok=(one['health']>=450 and one['upright']==1 and one['updates']==one['mismatch']==one['storm_wake']==one['silent_mismatch']==0 and one['switch']<=200 and one['p99']<.2 and v('nQ')==1500 and all(x>=y for x,y in zip(two.values(),[25,80,70,35,30,25])))
 return dict(passed=bool(ok),one=one,two=two,stream=raw,access=source)
def check_row(a,d):
 assert np.isfinite(a).all()
 active=np.flatnonzero(a[15000:,4])
 vv=lambda i,j:1000*a[i:j,0].mean()
 v=dict(health_v=vv(0,1500),early=vv(4500,6000),late_v=vv(12000,15000),pure_v=vv(13500,15000),
 late_cap=a[12000:15000,2].sum(),pure_cap=a[13500:15000,2].sum(),injury_cap=a[3000:15000,2].sum(),
 injury_v=vv(3000,15000),upright=np.mean(a[:1500,1]>.7),updates=a[:1500,7].sum(),storm_wake=(a[1500:3000,4]>0).sum(),fall=float(a[:,1].min()<0),
 switch_ms=(active[-1]+1)*20 if active.size else 0,p99_ms=np.percentile(a[:,8],99)/1000)
 for k,b in v.items():assert abs(float(d[k])-b)<1e-8,(k,d[k],b)
 assert not a[13500:15000,[5,7]].any()
 silent=a[:,4]==0
 assert a[silent,49:57].astype('f').tobytes()==a[silent,57:65].astype('f').tobytes()
 assert not a[:1500,7].any()
if __name__=='__main__':
 result=precheck()
 print(result)
 P('results/precheck.json').write_text(json.dumps(result,indent=2))
 if not result['passed']:sys.exit(2)

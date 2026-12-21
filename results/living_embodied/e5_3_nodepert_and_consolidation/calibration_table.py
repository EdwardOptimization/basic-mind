from analyze import *
records=[]
for path in sorted(Path('results').glob('cal*.csv'),key=lambda p:p.stat().st_mtime):
 if 'timing' in path.name:continue
 x=[r for r in read(path.stem) if r['branch']=='live']
 lives=defaultdict(list)
 for r in x:lives[r['arm'],r['test'],r['seed']].append(r)
 req=[v for v in lives.values() if min(float(z['low']) for z in v[:2])>0]
 avail=[v for k,v in lives.items() if k[1]!='crawler' and min(float(z['low']) for z in v)>0]
 gain=[v for k,v in lives.items() if k[1]=='gain']
 active=lambda v:sum(int(z['active']) for z in v[2:10])
 delays=[int(v[-1]['last_ms']) for v in avail]
 records.append(dict(id=path.stem,prefix_fall=len(lives)-len(req),opens=sum(int(y['active']) for y in x if int(y['start'])<60),awake=sum(active(v)>0 for v in req),gain_active=sum(map(active,gain)),gain_awake=sum(active(v)>0 for v in gain),up_repairs=len(avail),timeouts=sum(d>200 for d in delays),max_ms=max(delays)))
save('filter_search',records)
print(records[-1])

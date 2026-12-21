import glob,csv
for path in sorted(glob.glob('results/cal*.csv')):
 if 'timing' in path:continue
 rows=[r for r in csv.DictReader(open(path)) if r['branch']=='live']
 per={}
 for r in rows:per.setdefault((r['arm'],r['test'],r['seed']),[]).append(r)
 a=sum(int(r['active']) for r in rows if int(r['start'])<60)
 delay=[int(v[-1]['last_ms']) for k,v in per.items() if k[1]!='crawler' and min(float(r['low']) for r in v)>0]
 gain=[sum(int(r['active']) for r in v[2:-1]) for k,v in per.items() if k[1]=='gain']
 print(path,a,max(delay),sum(x>200 for x in delay),len(delay),sum(x>0 for x in gain),sum(gain))

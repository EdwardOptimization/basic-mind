from common import *
name=sys.argv[1]
rows=[r for r in csv.DictReader(open('results/'+name+'.csv')) if r['branch']=='live']
assert len(rows)==4*4*8*11
up=0;maxd=0;seen=0;falls=0
for k in {(r['arm'],r['test'],r['seed']) for r in rows}:
 a=[r for r in rows if (r['arm'],r['test'],r['seed'])==k]
 assert all(int(r['active'])==int(r['writes'])==int(r['diff'])==0 for r in a[:2])
 assert all(float(r['torque'])==0 and float(r['silent'])==0 for r in a)
 if min(float(r['low']) for r in a[:2])<=0:falls+=1;continue
 if k[1]!='crawler' and min(float(r['low']) for r in a)>0:
  up+=1;maxd=max(maxd,int(a[-1]['last_ms']))
  assert int(a[-1]['last_ms'])<=200
 seen+=int(sum(int(r['active']) for r in a[2:10])>0)
print(name,'prefix_falls',falls,'awake',seen,'upright_repairs',up,'max_ms',maxd)
assert seen==128-falls and up>0

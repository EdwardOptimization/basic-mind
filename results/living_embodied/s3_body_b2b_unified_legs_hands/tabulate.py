from stats import *
from sealed import bodies
def table(rows,keys):
 print(' '.join(keys))
 for r in rows:print(' '.join(str(r[k]) if k in ['body','arm','seed'] else ('%.5f'%float(r[k]) if r.get(k) else '-') for k in keys))
if __name__=='__main__':
 rows=list(csv.DictReader(open('results/summary.csv')))
 both=[r for r in rows if r['seed']=='all']
 table(both,'body arm K K3 strict life cos6 DiD heavy reLate diag flip flipStrict'.split())
 table([r for r in both if r['arm']=='B'],'body fwd_median inv_median surprise_median dead_median live_median noplastic wrong double off'.split())
 print('per seed')
 for body in bodies:
    print(body,[round(float(r['K']),4) for r in rows if r['seed']!='all' and r['body']==body])

from run import *
import json
stats=json.load(open('results/summary.json'))
def entry(table,a,t=None,**kw):
 return next(r for r in stats[table] if r.get('arm')==a and (not t or r['test']==t) and all(r[k]==v for k,v in kw.items()))
def grp(a,t):return entry('groups',a,t)
def curve(a,t,j=210):return entry('curves',a,t,elapsed=j)
def safety(a):return entry('safety',a)
def pair(a):return entry('paired',a)
def oracle(t,m='pure'):return next(x for x in stats['oracle'] if x['task']==t and x['mode']==m)
def eff(t,l,k='success'):return entry('effects',None,t,metric=k,effect=l)
def mask(a,j):return entry('masks',a,mask=j)
def pct(x):return f'{x*100:.1f}%' if x is not None else '—'
def rate(a):return np.mean([grp(a,t)['rate'] for t in tests])
leader=stats['leader'];champ=stats['champion']

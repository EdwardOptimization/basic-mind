from run import *
name=sys.argv[1]
suite(3001,8,[('S1',2,anchor)],name)
d=np.genfromtxt('results/'+name+'.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
def dom(r):
 q=np.array([r['m'+str(i)].sum() for i in range(4)])
 return q.argmax() if q.sum() else -1
for t in tests[:-1]:
 for s in range(3001,3009):
  z=d[(d['test']==t)&(d['seed']==s)]
  r=z[z['branch']=='live']
  up=r['low'].min()>0
  a=r[np.isin(r['start'],[240,450] if t=='aba' else [300])]
  if t=='aba':
   p=z[(z['start']==480)&(z['branch']=='P')]
   print(s,dom(r[2:8]),dom(r[9:15]),dom(p),p['first'].item(),up)
  if a['last_ms'].max()>200 or r[:2]['active'].sum() or t=='gain':print(t,s,up,a['last_ms'].max(),r[:2]['active'].sum(),r[2:10]['active'].sum())

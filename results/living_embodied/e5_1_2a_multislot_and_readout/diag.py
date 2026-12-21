from run import *
for path in sys.argv[1:]:
 rows=list(csv.DictReader(open('results/'+path+'.csv')))
 for arm in dict.fromkeys(x['arm'] for x in rows):
  for test in tests:
   rr=[x for x in rows if x['arm']==arm and x['test']==test]
   if not rr:continue
   print(arm,test)
   for seed in dict.fromkeys(x['seed'] for x in rr):
    r=[x for x in rr if x['seed']==seed]
    live=[x for x in r if x['branch']=='live']
    print(seed, min(float(x['low']) for x in live)>0, sum(int(x['active']) for x in live[:2]),[int(x['last_ms']) for x in live if int(x['start']) in ([240,450] if test=='aba' else [300])],max(int(x['used']) for x in r),[(round(float(x['sum_v'])/1.5),x['first'],*[int(x[f'm{i}']) for i in range(4)]) for x in r if x['branch']=='P' and (test=='aba' or x['start']=='270')])
